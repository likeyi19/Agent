"""Data-only native invocation through the existing publication and process owners."""
import json
from pathlib import Path
import shutil
import tempfile
import zipfile
from functools import lru_cache
from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import digest, AuthorityError
from agent.tools._file_identity import pins as file_pins
from agent.tools._native_process import call, run, r_environment
from agent.tools.data.authority_context import current
from . import meme_suite, msbio
from .native_publication import NativePublication
from .sequence_prediction import write, read
from .native_runtimes import R_RUNTIMES, rscript, macs3

TOOL = 'invoke_native_function'
KIND = 'native_callable'
CONTRACT = 'native-callable.v1'
PROFILE = digest(dict(contract=CONTRACT, adapter='typed objects; distinct returns mutations and files.v1'))
VERIFIER = dict(id='agent.native_callable', compatibility_version='1')
POLICY = 'native-callable-v1'
DELIVERY_FILES = {'outputs.zip': ('Complete native outputs', 'application/zip')}
RESULT_FIELDS = dict(status=(str,), contract_version=(str,), manifest_path=(str,), manifest_sha256=(str,),
    function_name=(str,), preview=(dict,), parameters=(dict,), native_output_type=(str,))


def arguments(values):
    return _serialize(values)


def files(value):
    names = value['output_files']
    if any(Path(n).is_absolute() or '..' in Path(n).parts for n in names):
        raise AuthorityError('Native publication files escape their managed destination')
    return names


def delivery_files(value):
    """Describe only actual data files in the accepted managed object closure."""
    import mimetypes
    root = Path(value['arguments']['output_dir']) / 'objects'
    return {Path(pin['path']).name: ('Native output: ' + Path(pin['path']).name,
        mimetypes.guess_type(pin['path'])[0] or 'application/octet-stream')
        for pin in value['files'] if Path(pin['path']).parent == root}


publication = NativePublication(tool=TOOL, kind=KIND, contract=CONTRACT, profile=PROFILE,
    verifier=VERIFIER, files=files, arguments=arguments, outputs={})
load, result, verify_publication, verify_result, recover = (getattr(publication, k) for k in ('load', 'result', 'verify_publication', 'verify_result', 'recover'))


def packages():
    # Existing trusted runtime configuration remains the package boundary.
    from .native_matrix import PACKAGES
    return {**{p.package: p for p in PACKAGES}, **{p: None for p in R_RUNTIMES}, 'MACS3': None, 'bedtools': None,
            'epiagent': None, 'epizoo': None, 'scipy': None, 'numpy': None, 'faiss': None, 'goatools': None, meme_suite.PACKAGE: None, msbio.PACKAGE: None}


def executable(package):
    owner = packages()[package]
    if package in ('epiagent', 'epizoo', 'scipy', 'numpy', 'faiss', 'goatools'):
        import sys
        return Path(sys.executable)
    if package == msbio.PACKAGE:
        return Path(msbio.resolve()['resource']['files']['launcher']['path'])
    if package == meme_suite.PACKAGE:
        return meme_suite.runtime() / 'xstreme'
    if package == 'MACS3': return macs3()
    if package == 'bedtools':
        path = shutil.which('bedtools')
        if path is None:
            raise ValueError('Provision the installed bedtools runtime')
        return Path(path).resolve()
    if package in R_RUNTIMES:
        path = rscript(package)
        if not path.is_file(): raise ValueError('Provision the installed ' + package + ' runtime')
        return path
    return owner.python_executable()


@lru_cache(maxsize=None)
def _discover(exe, package):
    # No data are loaded and no provider is imported. The shared process owner
    # applies the same resource boundary as execution.
    with tempfile.TemporaryDirectory(prefix='agent-native-metadata-') as temp:
        log = Path(temp) / 'metadata.json'
        is_r = package in R_RUNTIMES
        script = Path(__file__).parent / ('r/native_callable.R' if is_r else 'native_callable_worker.py')
        command = [exe, '--vanilla' if is_r else '-I', str(script), '--discover', package]
        if package in ('MACS3', 'bedtools'):
            import sys
            runner = str(Path(exe).parent / 'python') if package == 'MACS3' else sys.executable
            command = [runner, '-I', str(Path(__file__).with_name('native_cli_worker.py')), '--discover', exe]
        metadata_path = Path(temp) / 'result.json'
        command.extend(['*', str(metadata_path)])
        code = run(command, log, environment=r_environment())
        if code: raise ValueError('Installed native metadata discovery failed: ' + log.read_text()[-2000:])
        return json.loads(metadata_path.read_text())


def discover(package, function=None):
    if package == msbio.PACKAGE:
        return msbio.discover(function)
    if package == meme_suite.PACKAGE:
        executable(package)
        return meme_suite.discover(function)
    # The isolated worker imports a package once. Keep the installed definitions
    # local and return only names or the selected function to the caller.
    result = _discover(str(executable(package)), package)
    return dict(result, functions=[row if function else dict(name=row['name'])
        for row in result['functions'] if function is None or row['name'] == function])


def parameter_metadata(package, function):
    """Project the same installed signature exposed by Native Functions."""
    from agent.tools._native_process import NativeExecutionError
    if package not in packages():
        return {}
    try:
        definitions = discover(package, function)['functions']
    except NativeExecutionError as error:
        from agent.application.shared_resources import current_scientific_library
        import os
        if (error.code != 'NATIVE_EXECUTION_UNAVAILABLE' or current_scientific_library() is not None
                or os.environ.get('AGENT_SCIENTIFIC_RESOURCE_ROOT')):
            raise
        # Discovery without a configured operator library is supported. The
        # registry marks these fields explicitly unknown, never optional.
        return {}
    if not definitions or definitions[0].get('limitation'):
        return {}
    result = dict(definitions[0].get('forwarded_parameters', {}))
    for param in definitions[0]['parameters']:
        if param['parameter_kind'].startswith('VAR_'):
            continue
        row = dict(required=param['required'])
        if param.get('help'):
            row['description'] = param['help']
        for k in ('types', 'annotation', 'choices', 'nullable', 'editor_types'):
            if param.get(k) and not (k == 'editor_types' and param[k] == param.get('types')):
                row[k] = param[k]
        if package in ('MACS3','bedtools'):
            row['types'] = [dict(integer='int', number='float', string='str', boolean='bool',
                                 list='list')[param['kind']]]
            row['nullable'] = False
        if not param['required']:
            if param['default_known']:
                row['default_when_omitted'] = param['default']
                if param['default'] is None and package not in ('MACS3','bedtools'):
                    row['nullable'] = True
            else:
                row['native_default'] = param['default_label']
        if package == 'MACS3':
            # The AI adapter supplies literal CLI flags, not argparse destinations.
            for option in param['options']:
                if option.startswith('--'):
                    result[option[2:]] = row
        else:
            result[param['name']] = row
    return result


def invoke(package, function_name, inputs, parameters, output_dir, outputs=None, save_inputs=()):
    return execute(dict(package=package, function_name=function_name, inputs=inputs,
        parameters=parameters, output_dir=output_dir, save_inputs=save_inputs, **({'outputs': outputs} if outputs is not None else {})))


def same_training_inputs(previous, current):
    """Identify data and constructor choices. TrainingState checks the actual runtime settings."""
    def identity(items):
        result = {}
        for key, item in items.items():
            ignored = {'device'}
            if item.get('sha256'):
                ignored.update(('resource_id', 'path', 'filename'))
            result[key] = {k:v for k,v in item.items() if k not in ignored}
        return result

    old, new = identity(previous), identity(current)
    if old == new:
        return True
    # An explicit dataset default and an omitted one describe the same stream.
    from inspect import signature
    from epiagent import dataset
    from .native_model_objects import build_loader

    def defaults(fn, supplied):
        options = {k:p.default for k,p in signature(fn).parameters.items() if p.default is not p.empty}
        return {**options, **supplied}

    for items in (old, new):
        loader = items['train_dataloader']
        options = loader['options'] = defaults(build_loader, loader['options'])
        if options['dataset']:
            factory = getattr(dataset, options['dataset'])
            options['dataset_kwargs'] = defaults(factory, options['dataset_kwargs'] or {})
    return old == new


def execute(values, execution_identity=None, *, checkpoint_parent=None):
    values = arguments(values)
    if (values['package'] == 'epiagent' and values['function_name'].startswith('train.')
            and checkpoint_parent is None):
        from agent.tools.models.training_checkpoint import parent
        checkpoint_parent = parent(TOOL, values['parameters'], values['function_name'], values['inputs'])
    return call('native_callable', dict(values=values, execution_identity=execution_identity,
        checkpoint_parent=checkpoint_parent), lambda: _execute(values, execution_identity, checkpoint_parent))


def stage_paths(request, stage):
    """Give each operand a private root. Only explicitly retained inputs become outputs."""
    skip = set()
    staged = set()
    for index, (key, binding) in enumerate(request['inputs'].items()):
        kind = binding['adapter']
        if kind not in ('file', 'files', 'directory'):
            continue
        staged.add(key)
        base = stage / 'inputs' / str(index)
        members = binding.get('members', [binding])
        paths = []
        for i, item in enumerate(members):
            directory = base / str(i) if kind == 'files' else base
            name = item.get('relative_path', item['filename'])
            target = directory / name
            if Path(name).is_absolute() or '..' in Path(name).parts or target.exists():
                raise ValueError('Invalid or duplicate native input path')
            target.parent.mkdir(parents=True, exist_ok=True)
            if item.get('empty'):
                target.touch(exist_ok=False)
            else:
                shutil.copyfile(item['path'], target)
            if key not in request['save_inputs']:
                skip.add(target)
            paths.append(str(target))
        if kind == 'directory':
            value = str(base / Path(members[0]['relative_path']).parts[0])
        else:
            value = paths if kind == 'files' else paths[0]
        request['inputs'][key] = dict(adapter='value', value=value)
    work = stage / 'work'
    work.mkdir()
    for key, destination in request['outputs'].items():
        directory = isinstance(destination, dict)
        name = destination['directory'] if directory else destination
        if not name or Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Choose a relative managed destination')
        target = work / name
        (target if directory else target.parent).mkdir(parents=True, exist_ok=True)
        request['inputs'][key] = dict(adapter='value', value=str(target))
    request['save_inputs'] = [k for k in request['save_inputs'] if k not in staged]
    return skip


def collect_files(stage, skip):
    """Move generated files once. Retain the working tree in the complete archive."""
    produced = []
    for base in (stage / 'work', stage / 'inputs', stage / 'model'):
        if base.is_symlink():
            raise ValueError('Unexpected link in native outputs')
        for path in sorted(base.rglob('*')):
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise ValueError('Native outputs must be regular files or directories')
            if path in skip or path.is_dir():
                continue
            if '\\' in path.name or path.stat().st_nlink != 1:
                raise ValueError('Linked native files are unsupported')
            name = path.relative_to(base if base.name == 'work' else stage)
            target = stage / 'objects' / ('file-' + str(len(produced)) + ''.join(path.suffixes))
            if target.exists():
                raise ValueError('Native output identity collision')
            path.rename(target)
            produced.append(dict(name=str(name), file=target.name, archive='files/' + str(path.relative_to(stage))))
    return produced


def isolated_command(command, stage, sources, request):
    """Run the installed worker offline with no access to unrelated workspaces."""
    import sys
    sandbox = shutil.which('bwrap')
    if not sandbox:
        raise RuntimeError('Native isolation unavailable. Install Bubblewrap (bwrap) and enable user namespaces.')
    flags = [sandbox, '--unshare-all', '--die-with-parent', '--proc', '/proc', '--dev', '/dev',
             '--tmpfs', '/tmp', '--dir', '/tmp/home', '--chdir', str(stage / 'work')]
    project = Path(__file__).resolve().parents[4]
    paths = [Path(p) for p in ('/usr', '/bin', '/sbin', '/lib', '/lib64', '/etc/ld.so.cache', '/etc/fonts',
                               '/etc/alternatives/which', '/etc/localtime', '/etc/passwd', '/etc/group', '/sys/devices/system/cpu')]
    paths.extend([Path(sys.prefix), Path(command[0]).parent.parent, project / 'src', project / 'third_party'])
    # File and folder operands already have private copies. Only readers
    # constructing objects need direct read access to pinned originals.
    paths.extend(Path(pin['path']) for pin in sources)
    if request.get('checkpoint_parent'):
        from agent.tools.models.training_checkpoint import directory
        from agent.tools.training_history import attempt_path
        parent = request['checkpoint_parent']['attempt']
        paths.append(directory(parent))
        # The trainer checks the saved byte count and digest of this prefix.
        history = attempt_path(parent)
        if not request['parameters'].get('warm_start') and history.is_file() and history.resolve() == history:
            paths.append(history)
    for path in dict.fromkeys(paths):
        if path == Path('/'):
            raise ValueError('Invalid isolated runtime root')
        if path.exists():
            flags.extend(['--ro-bind', str(path), str(path)])
    for device in Path('/dev').glob('nvidia*'):
        flags.extend(['--dev-bind', str(device), str(device)])
    # Training progress and committed checkpoints live beside this call's destination.
    writable = stage.parent.parent if 'training_attempt' in request else stage
    flags.extend(['--bind', str(writable), str(writable)])
    env = {k: v for k, v in r_environment().items() if k in (
        'PATH', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH', 'CUDA_VISIBLE_DEVICES', 'PYTORCH_ALLOC_CONF',
        'PYTORCH_CUDA_ALLOC_CONF', 'R_ENVIRON_USER', 'R_PROFILE_USER', 'MPLBACKEND',
        'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS',
        'NUMEXPR_NUM_THREADS', 'RAYON_NUM_THREADS', 'POLARS_MAX_THREADS')}
    env.update(HOME='/tmp/home', TMPDIR='/tmp', NUMBA_CACHE_DIR='/tmp/numba')
    return flags + command, env


def _execute(values, execution_identity, checkpoint_parent=None):
    args = values
    msbio_entry = (msbio.resolve(args['parameters'].get('resource_id'))
                   if args['package'] == msbio.PACKAGE else None)
    exe = Path(msbio_entry['resource']['files']['launcher']['path']) if msbio_entry else executable(args['package'])
    root = Path(args['output_dir']); root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()): raise ValueError('Native invocation destination is not empty; no automatic rerun')
    sources = {}
    reader_sources = {}
    inspected = set()
    bindings = [v for k,v in args['inputs'].items()
                if not checkpoint_parent or k not in ('model','classifier_model')]
    for binding in bindings:
        if binding['adapter'] in ('trainer', 'sequence_trainer'):
            bindings.extend([binding['model'],binding['loader']])
            if binding.get('val_loader'):
                bindings.append(binding['val_loader'])
        if isinstance(binding.get('group_embeddings'), dict):
            bindings.append(binding['group_embeddings'])
        for member in binding.get('members', []):
            bindings.append(dict(member, adapter='file'))
        if 'path' in binding:
            path = binding['path']
            if path not in sources:
                sources[path] = file_pins([path])[0]
            if sources[path]['sha256'] != binding['sha256']:
                raise AuthorityError('Selected input bytes changed')
            if binding['adapter'] != 'file':
                reader_sources[path] = sources[path]
            if binding['adapter'] in ('anndata', 'cell_loader') or binding['adapter'] == 'r_matrix' and binding.get('format') == 'h5ad':
                from .peak_h5ad import inspect as inspect_h5ad
                if path not in inspected:
                    inspect_h5ad(path, require_matrix=False, max_logical_bytes=None, storage_only=True)
                    inspected.add(path)
        elif binding['adapter'] in ('seam_tokenizer', 'goea_study', 'library_genome'):
            entries = binding['files']
            if file_pins(p['path'] for p in entries) != sorted(entries, key=lambda p:p['path']):
                raise AuthorityError('Resource bytes changed')
            for pin in entries:
                sources[pin['path']] = reader_sources[pin['path']] = pin
    sources = sorted(sources.values(), key=lambda p: p['path'])
    is_r = args['package'] in R_RUNTIMES
    script = Path(__file__).parent / ('r/native_callable.R' if is_r else 'native_callable_worker.py')
    cli = args['package'] in ('MACS3', 'bedtools')
    if cli:
        script = Path(__file__).with_name('native_cli_worker.py')
    is_meme = args['package'] == meme_suite.PACKAGE
    if is_meme:
        if args['function_name'] not in meme_suite.FUNCTIONS:
            raise ValueError('Select a supported MEME Suite interface.')
        script = Path(meme_suite.__file__).resolve()
        exe = meme_suite.utility(exe.parent, args['function_name']) if args['function_name'] == 'iupac2meme' else exe.with_name(args['function_name'])
    if msbio_entry:
        script = Path(msbio.__file__).resolve()
    implementation_paths = [script, exe.resolve()]
    if not is_r and args['function_name'].startswith('pl.'):
        implementation_paths.append(script.with_name('figure_fonts.py'))
    implementation = file_pins(implementation_paths)
    with tempfile.TemporaryDirectory(prefix='.msbio-' if msbio_entry else '.invocation-', dir=root) as temp:
        stage = Path(temp)
        request = dict(package=args['package'], function=args['function_name'], inputs=dict(args['inputs']), save_inputs=args.get('save_inputs', []),
            parameters=args['parameters'], outputs=args.get('outputs', {}), stage=str(stage))
        from agent.tools import training_progress
        if training_progress.current() is not None:
            request['training_attempt'] = training_progress.current()
            if args['package'] == 'epiagent' and args['function_name'] in training_progress.TRAINING_FUNCTIONS['epiagent']:
                request['checkpoint_parent'] = checkpoint_parent
            training_progress.phase('preparing_data')
        produced = []
        if not (is_meme or msbio_entry):
            skip = stage_paths(request, stage)
        if is_r:
            request['inputs'] = prepare_r_inputs(request['inputs'], stage)
        if cli: request['executable'] = str(exe)

        import sys
        runner = exe.parent / 'python' if args['package'] == 'MACS3' else sys.executable if cli else exe
        if is_meme:
            meme_suite.direct(request, stage, root)
        elif msbio_entry:
            msbio.direct(request, stage, root, msbio_entry)
        else:
            argument = str(stage / 'request.json')
            Path(argument).write_text(json.dumps(request, allow_nan=False))
            try:
                command, environment = isolated_command(
                    [str(runner), '--vanilla' if is_r else '-I', str(script), argument], stage, reader_sources.values(), request)
            except RuntimeError as exc:
                write(root / 'failure.json', dict(type='IsolationError', message=str(exc), native_execution='not_started'))
                raise
            code = run(command, stage / 'native.log', environment=environment)
            if any(p.is_symlink() for p in stage.iterdir()):
                raise AuthorityError('Native execution produced an indirect path')
            (stage / 'native.log').replace(root.parent / 'native.log')
            if code:
                if (stage / 'error.json').is_file():
                    error = read(stage / 'error.json')
                else:
                    with (root.parent / 'native.log').open('rb') as log:
                        diagnostic = log.read(4096).decode(errors='replace').strip()
                    isolation = diagnostic.startswith('bwrap:')
                    error = dict(type='IsolationError' if isolation else 'WorkerError',
                                 message=('Native isolation unavailable. Check Bubblewrap and user namespaces. '
                                          + diagnostic if isolation else 'Native process exited with code ' + str(code)
                                          + '. See the retained native log.'),
                                 native_execution='not_started' if isolation else 'failed')
                write(root / 'failure.json', error)
                if (stage / 'execution.json').is_file(): shutil.copyfile(stage / 'execution.json', root / 'execution.json')
                if error.get('type') == 'OptimalTransportError':
                    from agent.tools._native_process import NativeExecutionError
                    raise NativeExecutionError('EXACT_OT_FAILED', error['message'])
                raise ValueError(error['native_execution'] + ': ' + error['message'])
            produced = collect_files(stage, skip)
        receipt = read(stage / 'execution.json')
        native_implementation = receipt.get('implementation', [])
        if native_implementation and file_pins(p['path'] for p in native_implementation) != sorted(native_implementation, key=lambda p:p['path']):
            raise AuthorityError('Native implementation changed during execution')
        implementation = sorted({p['path']: p for p in implementation + native_implementation}.values(), key=lambda p:p['path'])
        receipt['implementation'] = implementation
        receipt['input_construction'] = args['inputs']
        receipt['save_inputs'] = args.get('save_inputs', [])
        receipt['outputs'] = args.get('outputs', {})
        if 'checkpoint_parent' in request:
            from agent.tools.models.training_checkpoint import public_pointer
            receipt['checkpoint_parent'] = public_pointer(checkpoint_parent)
        preview = read(stage / 'preview.json')
        if produced:
            preview['produced_files'].extend(produced)
            data = read(stage / 'result.json')
            data['produced_files'].extend(produced)
            (root / 'result.json').write_text(json.dumps(data, allow_nan=False))
        else:
            (stage / 'result.json').rename(root / 'result.json')
        shutil.move(str(stage / 'objects'), root / 'objects')
        write(root / 'execution.json', receipt)
    if file_pins(p['path'] for p in sources) != sources or file_pins(p['path'] for p in implementation) != implementation:
        raise AuthorityError('Input or invocation implementation changed during native execution')
    training_progress.phase('verifying_publication')
    with zipfile.ZipFile(root / 'outputs.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(root / 'result.json', 'result.json')
        paths = {item['file']: item['archive'] for item in produced}
        for path in sorted((root / 'objects').iterdir()):
            if path.is_symlink() or not path.is_file():
                raise ValueError('Invalid native publication member')
            archive.write(path, paths.get(path.name, 'objects/' + path.name), compress_type=zipfile.ZIP_STORED if path.suffix == '.pth' else zipfile.ZIP_DEFLATED)
    summary = dict(status='partial' if receipt.get('native_execution') == 'partial' else 'success',
        contract_version=CONTRACT,
        function_name=args['package'] + '.' + args['function_name'], preview=preview,
        parameters=args['parameters'], native_output_type=receipt['native_output_type'])
    if 'ot_max_iterations' in receipt:
        summary['parameters'] = dict(summary['parameters'], ot_max_iterations=receipt['ot_max_iterations'])
    output_files = sorted(str(p.relative_to(root)) for p in root.rglob('*') if p.is_file())
    manifest = dict(contract=CONTRACT, profile=PROFILE, arguments=args, execution_identity=execution_identity,
        native_completion='succeeded', sources=sorted(sources + implementation, key=lambda p: p['path']), output_files=output_files,
        files=file_pins(root / n for n in output_files), result=summary)
    path = root / 'manifest.json'; checksum = write(path, manifest)
    if current() is not None: current().register_execution(KIND, root, execution_identity)
    return verify_publication(path, expected_sha256=checksum)


def prepare_r_inputs(bindings, stage):
    """Explicit structural conversion, using the existing sparse matrix exchange."""
    import anndata as ad
    from scipy import sparse
    from scipy.io import mmwrite
    from .native_callable_worker import construct
    work = stage / 'work'
    (stage / 'objects').mkdir()
    result = {}
    for index, (key, binding) in enumerate(bindings.items()):
        adapter = binding['adapter']
        if adapter in ('r_matrix', 'anndata', 'matrix', 'array', 'sparse', 'numpy'):
            specification = dict(binding)
            if adapter == 'r_matrix':
                specification['adapter'] = 'anndata' if binding.get('format') == 'h5ad' else 'matrix'
            value = construct(specification, work)
            rows = columns = None
            if isinstance(value, ad.AnnData):
                rows, columns = value.obs_names.tolist(), value.var_names.tolist()
                value = value.X
            if binding.get('orientation') == 'transpose':
                value = value.T; rows, columns = columns, rows
            destination = stage / (str(index) + '.mtx')
            dense = not sparse.issparse(value)
            # Matrix::readMM supports coordinate storage only.
            mmwrite(destination, sparse.coo_matrix(value) if dense else value, symmetry="general")
            result[key] = dict(adapter='r_matrix', path=str(destination), dense=dense, row_names=rows, column_names=columns)
        elif adapter == 'dataframe':
            if binding.get('options'):
                raise ValueError('R data-frame construction currently supports an explicit separator and header row; extra parsing options are unavailable')
            result[key] = dict(adapter='r_dataframe', path=binding['path'], separator=binding.get('separator', ','))
        elif adapter in ('value', 'vector', 'list'):
            result[key] = binding
        elif adapter == 'column':
            result[key] = dict(adapter='vector', value=construct(binding, work))
        else:
            raise ValueError('No R object adapter for ' + adapter)
    return result
