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


@lru_cache(maxsize=128)
def _discover(exe, package, name):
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
        command.extend([name or '', str(metadata_path)])
        code = run(command, log, environment=r_environment())
        if code: raise ValueError('Installed native metadata discovery failed: ' + log.read_text()[-2000:])
        return json.loads(metadata_path.read_text())


def discover(package, function=None):
    if package == msbio.PACKAGE:
        return msbio.discover(function)
    if package == meme_suite.PACKAGE:
        executable(package)
        return meme_suite.discover(function)
    return _discover(str(executable(package)), package, function)


def invoke(package, function_name, inputs, parameters, output_dir, outputs=None):
    return execute(dict(package=package, function_name=function_name, inputs=inputs,
        parameters=parameters, output_dir=output_dir, **({'outputs': outputs} if outputs is not None else {})))


def same_training_inputs(function, previous, inputs, parameters):
    """Compare effective native options, including omitted loader and trainer defaults."""
    import inspect
    from epiagent import train, dataset
    from .native_model_objects import build_loader

    def defaults(fn, supplied):
        bound = inspect.signature(fn).bind_partial(**supplied)
        bound.apply_defaults()
        return bound.arguments

    def bindings(items):
        result = {key: {k:v for k,v in item.items() if k != 'device'} for key,item in items.items()}
        loader = result['train_dataloader']
        options = defaults(build_loader, loader['options'])
        if options['dataset']:
            factory = getattr(dataset, options['dataset'])
            options['dataset_kwargs'] = defaults(factory, options['dataset_kwargs'] or {})
        loader['options'] = options
        return result

    fn = getattr(train, function.split('.')[-1])
    controls = {'resume_checkpoint', 'warm_start', 'extra_steps', 'num_steps', 'log_steps',
                'save_steps', 'save_dir', 'device', 'optimizer_fused'}

    def settings(values):
        return {k:v for k,v in defaults(fn, values).items() if k not in controls}

    return settings(previous['parameters']) == settings(parameters) and (
        previous['inputs'] == inputs or bindings(previous['inputs']) == bindings(inputs))


def execute(values, execution_identity=None, *, checkpoint_parent=None):
    values = arguments(values)
    if (values['package'] == 'epiagent' and values['function_name'].startswith('train.')
            and checkpoint_parent is None):
        from agent.tools.models.training_checkpoint import parent
        checkpoint_parent = parent(TOOL, values['parameters'], values['function_name'], values['inputs'])
    return call('native_callable', dict(values=values, execution_identity=execution_identity,
        checkpoint_parent=checkpoint_parent), lambda: _execute(values, execution_identity, checkpoint_parent))


def _selected_files(binding):
    from .native_callable_worker import read_result, selected_descriptor
    root = Path(binding['root'])
    path = binding['result_path']
    available = {pin['path']: pin for pin in binding['files']}
    receipt = available[path]
    if Path(path) != root.parent / 'result.json' or binding['result_sha256'] != receipt['sha256']:
        raise AuthorityError('Accepted result identity changed')
    context = current()
    def read(name, sha):
        return read_result(name, sha, receipt['size_bytes'])
    data = context.read_manifest(path, receipt['sha256'], read) if context else read(path, receipt['sha256'])
    selected = selected_descriptor(binding, data)

    def members(value):
        if isinstance(value, dict):
            for name, item in value.items():
                if name in ('file', 'embeddings') and 'encoding' in value and isinstance(item, str):
                    yield str(root / item)
                elif value.get('encoding') != 'json':
                    yield from members(item)
        elif isinstance(value, list):
            for item in value:
                yield from members(item)

    paths = set(members(selected))
    if any(name not in available or Path(name).parent != root for name in paths):
        raise AuthorityError('Unbound native object member')
    return [receipt, *(available[name] for name in sorted(paths))]


def _execute(values, execution_identity, checkpoint_parent=None):
    args = values
    msbio_entry = (msbio.resolve(args['parameters'].get('resource_id'))
                   if args['package'] == msbio.PACKAGE else None)
    exe = Path(msbio_entry['resource']['files']['launcher']['path']) if msbio_entry else executable(args['package'])
    root = Path(args['output_dir']); root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()): raise ValueError('Native invocation destination is not empty; no automatic rerun')
    sources = []
    bindings = list(args['inputs'].values())
    for binding in bindings:
        if binding['adapter'] in ('trainer', 'sequence_trainer'):
            bindings.extend([binding['model'],binding['loader']])
            if binding.get('criterion'):
                bindings.append(binding['criterion'])
            if binding.get('val_loader'):
                bindings.append(binding['val_loader'])
        if binding['adapter'] == 'cell_loader' and 'source' in binding:
            bindings.append(binding['source'])
        if 'path' in binding:
            pin = file_pins([binding['path']])[0]
            if pin['sha256'] != binding['sha256']: raise AuthorityError('Selected input bytes changed')
            sources.append(pin)
            if binding['adapter'] == 'anndata' or binding['adapter'] == 'r_matrix' and binding.get('format') == 'h5ad':
                from .peak_h5ad import inspect as inspect_h5ad
                inspect_h5ad(binding['path'], require_matrix=False, max_logical_bytes=None)
        elif binding['adapter'] in ('accepted', 'goea_study', 'library_genome'):
            entries = _selected_files(binding) if binding['adapter'] == 'accepted' else binding['files']
            if file_pins(p['path'] for p in entries) != sorted(entries, key=lambda p:p['path']):
                raise AuthorityError('Accepted input bytes changed')
            sources.extend(entries)
    sources = sorted({p['path']: p for p in sources}.values(), key=lambda p: p['path'])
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
        request = dict(package=args['package'], function=args['function_name'], inputs=args['inputs'],
            parameters=args['parameters'], outputs=args.get('outputs', {}), stage=str(stage))
        from agent.tools import training_progress
        if training_progress.current() is not None:
            request['training_attempt'] = training_progress.current()
            if args['package'] == 'epiagent' and args['function_name'] in training_progress.TRAINING_FUNCTIONS['epiagent']:
                request['checkpoint_parent'] = checkpoint_parent
            training_progress.phase('preparing_data')
        if is_r:
            request['inputs'] = prepare_r_inputs(args['inputs'], stage)
        if cli: request['executable'] = str(exe)
        write(stage / 'request.json', request)
        argument = str(stage / 'request.json')
        import sys
        runner = exe.parent / 'python' if args['package'] == 'MACS3' else sys.executable if cli else exe
        if is_meme:
            meme_suite.direct(request, stage, root)
        elif msbio_entry:
            msbio.direct(request, stage, root, msbio_entry)
        else:
            code = run([str(runner), '--vanilla' if is_r else '-I', str(script), argument], stage / 'native.log', environment=r_environment())
            shutil.copyfile(stage / 'native.log', root.parent / 'native.log')
            if code:
                error = read(stage / 'error.json') if (stage / 'error.json').is_file() else dict(message='Native process failed; see retained diagnostic', native_execution='failed')
                write(root / 'failure.json', error)
                if (stage / 'execution.json').is_file(): shutil.copyfile(stage / 'execution.json', root / 'execution.json')
                if (stage / 'unpublished.json').is_file():
                    shutil.copyfile(stage / 'unpublished.json', root / 'unpublished.json')
                    shutil.copytree(stage / 'objects', root / 'unpublished-objects')
                if error.get('type') == 'OptimalTransportError':
                    from agent.tools._native_process import NativeExecutionError
                    raise NativeExecutionError('EXACT_OT_FAILED', error['message'])
                raise ValueError(error['native_execution'] + ': ' + error['message'])
        receipt = read(stage / 'execution.json')
        native_implementation = receipt.get('implementation', [])
        if native_implementation and file_pins(p['path'] for p in native_implementation) != sorted(native_implementation, key=lambda p:p['path']):
            raise AuthorityError('Native implementation changed during execution')
        implementation = sorted({p['path']: p for p in implementation + native_implementation}.values(), key=lambda p:p['path'])
        receipt['implementation'] = implementation
        receipt['input_construction'] = args['inputs']
        if 'checkpoint_parent' in request:
            from agent.tools.models.training_checkpoint import public_pointer
            receipt['checkpoint_parent'] = public_pointer(checkpoint_parent)
        preview = read(stage / 'preview.json')
        (stage / 'result.json').rename(root / 'result.json')
        shutil.move(str(stage / 'objects'), root / 'objects')
        write(root / 'execution.json', receipt)
    if file_pins(p['path'] for p in sources) != sources or file_pins(p['path'] for p in implementation) != implementation:
        raise AuthorityError('Input or invocation implementation changed during native execution')
    training_progress.phase('verifying_publication')
    with zipfile.ZipFile(root / 'outputs.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(root / 'result.json', 'result.json')
        for path in sorted((root / 'objects').iterdir()):
            archive.write(path, 'objects/' + path.name, compress_type=zipfile.ZIP_STORED if path.suffix == '.pth' else zipfile.ZIP_DEFLATED)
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
    from .native_callable_worker import construct, selected_descriptor
    work = stage / 'work'; work.mkdir()
    (stage / 'objects').mkdir()
    result = {}
    for key, binding in bindings.items():
        adapter = binding['adapter']
        if adapter == 'accepted' and binding['descriptor']['encoding'] == 'r':
            descriptor = selected_descriptor(binding)
            result[key] = dict(adapter='r_accepted', path=str(Path(binding['root']) / descriptor['file']))
        elif adapter == 'accepted' and binding['descriptor']['encoding'] == 'file':
            result[key] = dict(adapter='file', path=construct(binding, work))
        elif adapter in ('r_matrix', 'anndata', 'matrix', 'array', 'sparse', 'numpy', 'accepted'):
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
            destination = stage / (key + '.mtx')
            mmwrite(destination, sparse.coo_matrix(value))
            result[key] = dict(adapter='r_matrix', path=str(destination), row_names=rows, column_names=columns)
        elif adapter == 'dataframe':
            if binding.get('options'):
                raise ValueError('R data-frame construction currently supports an explicit separator and header row; extra parsing options are unavailable')
            result[key] = dict(adapter='r_dataframe', path=binding['path'], separator=binding.get('separator', ','))
        elif adapter in ('column', 'value'):
            result[key] = dict(adapter='value', value=construct(binding, work))
        elif adapter == 'file':
            result[key] = dict(adapter='file', path=construct(binding, work))
        else:
            raise ValueError('No R object adapter for ' + adapter)
    return result
