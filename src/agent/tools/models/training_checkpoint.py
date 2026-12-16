"""Attempt-owned EpiAgent state. Only RunStore-derived roots can supply parents."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import re
import tempfile

from agent.tools._file_identity import file_sha256

VERSION = 1


def digest(value):
    return hashlib.sha256(json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def directory(attempt):
    root = Path(attempt['root'])
    return root.parent / ('.epiagent-' + digest(attempt))


def public_pointer(pointer):
    if pointer is not None:
        return {**pointer, 'attempt': {k:v for k,v in pointer['attempt'].items() if k != 'root'}}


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


def parent(tool, values, function=None):
    if type(values.get('warm_start',False)) is not bool or (values.get('extra_steps') is not None
            and (type(values['extra_steps']) is not int or values['extra_steps'] < 1)):
        raise ValueError('Use a boolean warm start and a positive extra iteration count')
    selector = values.get('resume_checkpoint')
    if selector is None:
        if values.get('warm_start') or values.get('extra_steps') is not None:
            raise ValueError('Select a parent checkpoint')
        return None
    from agent.orchestration.prior_outputs import training_attempts
    return discover(training_attempts(tool, function), selector)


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
    torch.cuda.set_rng_state_all(saved['cuda'])
    for key, generator in _generators(loader).items():
        generator.set_state(saved['generators'][key])


class TrainingState:
    def __init__(self, attempt, contract, parent=None, *, warm_start=False, extra_steps=None, split=True, source_sha256=None):
        self.source_sha256 = source_sha256
        self.attempt, self.contract, self.parent = attempt, contract, parent
        self.warm_start, self.extra, self.split = warm_start, extra_steps, split
        self.folder = directory(attempt)
        self.step = 0
        self.saved = None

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
        config = dict(contract=self.contract, native=_native_sources('train','model','dataset','tokenization'),
            runtime=dict(cuda=torch.version.cuda, devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]), settings=settings, torch=str(torch.__version__),
            components={k:type(v).__qualname__ for k,v in parts.items()},
            shapes={k:[(n,list(t.shape),str(t.dtype)) for n,t in v.state_dict().items()]
                    for k,v in parts.items() if k in ('model','classifier')},
            dataset=type(loader.dataset).__qualname__, count=len(loader.dataset), batch=loader.batch_size,
            workers=loader.num_workers, prefetch=loader.prefetch_factor, drop_last=loader.drop_last,
            sampler=type(loader.sampler).__name__, generators=sorted(_generators(loader)),
            cuda=torch.cuda.device_count(), deterministic=torch.are_deterministic_algorithms_enabled())
        self.signature = digest(config)
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=False)
        if not self.parent:
            return {}
        pointer = self.parent
        folder = directory(pointer['attempt'])
        path = folder / f"{pointer['step']:012}-{pointer['checkpoint']}.json"
        record = _read(path, pointer['attempt'])
        if (self.source_sha256 is not None and record.get('source_sha256', self.source_sha256) != self.source_sha256):
            raise ValueError('Checkpoint source changed')
        if record['signature'] != self.signature or self.attempt == pointer['attempt']:
            raise ValueError('Incompatible checkpoint identity or training configuration')
        if not self.warm_start and (steps < record['horizon'] or steps <= record['step']
                or self.extra is not None and steps != record['step'] + self.extra):
            raise ValueError('Keep the original schedule and specify total steps equal to completed plus extra steps')
        if self.warm_start and self.extra is not None:
            raise ValueError('Warm starts use a new total horizon')
        def load(key):
            path = member_path(pointer['attempt'], record, key)
            if file_sha256(_safe(path)) != record['files'][key]:
                raise ValueError('Checkpoint integrity failure')
            return torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        weights = parts.keys() & {'model', 'classifier'}
        data = {} if self.warm_start and record['split'] and weights <= record['files'].keys() else load('state')
        for key, part in parts.items():
            if not self.warm_start or key in ('model','classifier'):
                part.load_state_dict(load(key) if key in record['files'] else data['parts'][key])
        if self.warm_start:
            return {}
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
        if step != self.steps and step % self.cadence:
            return
        split = self.split and step == self.steps
        epoch, offset = divmod(step-1, len(self.loader))
        counters = dict(counters, optimizer_updates=step-counters['skips'])
        if 'classifier_skips' in counters:
            counters['classifier_optimizer_updates'] = step-counters['classifier_skips']
        record = dict(version=VERSION, attempt={k:v for k,v in self.attempt.items() if k != 'root'},
            source_sha256=self.source_sha256, parent=public_pointer(self.parent), warm_start=self.warm_start, save_steps=self.cadence,
            step=step, horizon=self.steps, epoch=epoch, position=offset+1, split=split,
            signature=self.signature, files={}, counters={k:v for k,v in counters.items() if k!='losses'})
        data = dict(counters=counters, parts={}, rng=_random_state(self.loader), epoch_rng=self.epoch_rng,
                    position=offset+1)
        def publish(key, value):
            path = member_path(self.attempt, record, key)
            atomic(path, lambda f: torch.save(value, f))
            record['files'][key] = file_sha256(path)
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
        if step == self.steps:
            del self.parts, self.loader
        # Keep the two latest complete boundaries of this attempt only.
        for old in sorted(self.folder.glob('*.json'), reverse=True)[2:]:
            old.unlink()
            (self.folder/(old.name.split('-')[0]+'.pt')).unlink(missing_ok=True)


def attach(model, options, **dependencies):
    settings = options.get('_checkpoint')
    if settings:
        model._agent_resume = TrainingState(contract=digest([settings['contract'], dependencies]),
            **{k:v for k,v in settings.items() if k != 'contract'})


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


def prepare_parent(tool, arguments, context):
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
    if mode == 'latest' and requested is not None:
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
    source = context.existing(args.get('input_path'))
    if source is None:
        invalid('Select the original training input to choose a checkpoint.')
    if selector and not re.fullmatch('[a-f0-9]{64}', selector):
        invalid('Select a saved checkpoint in this session.')
    from agent.tools.analysis.cell_representation import PT_TRAIN
    inherit = context.tool.selected_scientific_contract(args).selection['inherited_parameters']
    fixed = set(inherit) - {'steps','extra_steps','resume_checkpoint','warm_start','checkpoint_step',
                            'checkpoint_selection','log_steps','save_steps'}
    candidates = {}
    for attempt, previous in training_attempts(tool, with_arguments=True):
        if (previous.get('method') != 'epiagent' or str(source.path) != previous.get('input_path')
                or any(k in args and previous.get(k) != args[k] for k in
                       ('method', 'species', 'assembly', 'model_resource_id') if args.get(k) is not None)):
            continue
        if any(_serialize(args[k]) != previous[k] for k in fixed & args.keys() & previous.keys()):
            continue
        for pointer, record in available([attempt], selector or 'latest', requested):
            if (record.get('source_sha256', None if tool == PT_TRAIN else source.sha256) != source.sha256
                    or requested is not None and requested != record['step']):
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
        for key, (record, _) in candidates.items():
            parent_id = record['attempt']
            labels[key] = dict(run=parent_id['run'], operation=parent_id['step'], attempt=parent_id['attempt'],
                               saved=record['step'], target=record['horizon'], filename=filename,
                               saved_at=record.get('saved_at'))
        raise ScientificInputRequired(ScientificInputRequirement('resume_checkpoint', 'resume_checkpoint', 'scalar',
            choices=tuple(labels), applicability=dict(checkpoint_choices=labels, warm_start=warm,
                latest=mode == 'latest', observed_selection=True)), bindings=args)

    record, previous = candidates[selector]
    for key, value in previous.items():
        if key in inherit and key not in {
                'steps','extra_steps','resume_checkpoint','warm_start','checkpoint_step','checkpoint_selection'}:
            args.setdefault(key, value)
    if tool == PT_TRAIN and previous.get('training_genes') is None:
        if args.get('training_genes') is not None:
            invalid('This checkpoint used implicit all-gene supervision. Omit the positive list to continue it.')
        args.pop('training_genes', None)
        args['supervision'] = 'all'
    completed, horizon = record['step'], record['horizon']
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
