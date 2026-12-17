"""Official MSBio CLI through the shared native process boundary."""

from contextlib import contextmanager
from pathlib import Path
import fcntl
import json
import math
import os
import shutil
import tempfile
import time

from agent.tools._cancellation import cancellation_checkpoint
from agent.tools._native_process import run
from . import metascape_results
from .meme_suite import archive
from .sequence_prediction import library, read, write

PACKAGE = 'MSBio'
FUNCTION = 'sms.sh'
RESOURCE = 'msbio'
FILE_ROLES = ('launcher', 'image', 'license', 'pubkey', 'vmoptions', 'inventory')
LICENSE_FILES = dict(license='license.txt', pubkey='pubkey.pem', vmoptions='Cytoscape.vmoptions')
FORMATS = ('csv', 'txt', 'xlsx')
ID_TYPES = ('Symbol', 'Entrez', 'RefSeq', 'dbxref')
CLI_OPTIONS = dict(source_tax_id='-S', target_tax_id='-T', id_type='-t')
SETTINGS = ('min_overlap', 'min_enrichment', 'p_cutoff')
PARAMETERS = ('resource_id', 'input_format', 'one_list', 'skip_convert', *CLI_OPTIONS, *SETTINGS)


def resource_files(resource):
    if set(resource) != {'files', 'runtime_files'} or set(resource['files']) != set(FILE_ROLES):
        raise ValueError('Expected the qualified MSBio image, runtime, signed license and database inventory.')
    return {row['path']: row['sha256'] for row in (*resource['files'].values(), *resource['runtime_files'])}


def qualify(resource):
    files = resource['files']
    actual = read(files['inventory']['path'], files['inventory']['sha256'])
    if (actual['image_sha256'] != files['image']['sha256'] or actual['category_id'] != 16
            or actual['category_name'] != metascape_results.CATEGORY or not actual['n_terms']
            or actual['resource'] != metascape_results.RESOURCE):
        raise ValueError('MSBio image requires a checked native category 16 inventory.')
    if not os.access(files['launcher']['path'], os.X_OK):
        raise ValueError('The selected MSBio container launcher is unavailable.')
    license_dir = Path(files['license']['path']).parent
    if any(Path(files[key]['path']) != license_dir/name for key, name in LICENSE_FILES.items()):
        raise ValueError('The selected MSBio license directory differs from the official layout.')
    return actual


def entries(catalog):
    return [row for row in catalog.entries() if row['kind'] == RESOURCE]


def resolve(selection=None, *, bound_id=None, catalog=None):
    from .dna_variants import _resource
    catalog = library() if catalog is None else catalog
    options = entries(catalog)
    args = {'msbio_resource': selection}
    if bound_id:
        match = next((row for row in options if row['id'] == bound_id), None)
        if match is None or selection is not None and selection.casefold() not in (match['id'], match['label'].casefold()):
            raise ValueError('The bound MSBio installation differs from the selected resource.')
        args['msbio_resource'] = bound_id
    _resource(args, catalog, 'msbio_resource', options, 'Select an installed official MSBio TF-target release.')
    return catalog.get(args['msbio_resource'])


@contextmanager
def _serial():
    # MSBio Singularity shares host-local service ports.
    path = Path('/run/user') / str(os.getuid()) / 'agent-msbio.lock'
    with path.open('a') as lock:
        while True:
            cancellation_checkpoint()
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(.2)
        yield


def taxon(value):
    from agent.tools.data.go_resources import taxonomy
    return taxonomy(value)


def native_options(parameters, inventory, *, direct_call=False):
    if direct_call:
        import re
        for key in CLI_OPTIONS.keys() & parameters.keys():
            if parameters[key] is None or not re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.-]*', str(parameters[key])):
                raise ValueError('Expected a single MSBio CLI value for ' + key)
    else:
        validate_selection(parameters, inventory)
    if any(key in parameters and type(parameters[key]) is not bool for key in ('one_list', 'skip_convert')):
        raise ValueError('MSBio single-list and conversion switches are Boolean.')
    settings = {key: parameters[key] for key in SETTINGS if key in parameters}
    if not direct_call:
        for key, value in settings.items():
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f'Invalid native MSBio setting {key}.')
            if key == 'min_overlap' and type(value) is not int or key == 'p_cutoff' and not 0 < value <= 1:
                raise ValueError(f'Invalid native MSBio setting {key}.')
    return {'enrichment': dict(l_GO=True, S_go_category=[16], l_QC=True, S_qc_category=[16], **settings)}


def validate_selection(parameters, inventory):
    for key in ('source_tax_id', 'target_tax_id'):
        if key in parameters and str(taxon(parameters[key])) not in inventory[key + 's']:
            raise ValueError(f'{key} is unavailable in the selected MSBio release.')
    if 'id_type' in parameters and parameters['id_type'] not in ID_TYPES:
        raise ValueError('Unsupported MSBio identifier conversion type.')


def execute(entry, input_path, work, parameters, *, log, direct_call=False):
    inventory = qualify(entry['resource'])
    options = native_options(parameters, inventory, direct_call=direct_call)
    work.mkdir()
    data = work/'data'
    data.mkdir()
    home = work/'home'
    home.mkdir()
    files = entry['resource']['files']
    license_dir = Path(files['license']['path']).parent
    input_format = parameters.get('input_format', 'csv')
    if input_format not in FORMATS:
        raise ValueError('Select an MSBio input encoding of csv, txt or xlsx.')
    source_name = 'input.' + input_format
    shutil.copyfile(input_path, data/source_name)
    write(data/'option.json', options)
    command = [files['launcher']['path'], 'run', '--cleanenv', '--contain', '--home', str(home),
               '--writable-tmpfs', '--bind', f'{data}:/data', '--bind', f'{license_dir}:/license:ro',
               files['image']['path'], '/msbio/mylib/ms/smsbio2.sh',
               '-p', '-o', '/data/result', '--option', '/data/option.json']
    command.extend(flag for key, flag in (('one_list', '-u'), ('skip_convert', '-s')) if parameters.get(key))
    for key, flag in CLI_OPTIONS.items():
        if key in parameters:
            value = taxon(parameters[key]) if not direct_call and key.endswith('_tax_id') else parameters[key]
            command.extend((flag, str(value)))
    command.append('/data/' + source_name)
    if log.exists():
        descriptor, path = tempfile.mkstemp(prefix=log.stem + '-', suffix=log.suffix, dir=log.parent)
        os.close(descriptor)
        log = Path(path)
    else:
        log.touch(mode=0o600, exist_ok=False)
    # The container gets only the scratch directories, licensed input and
    # conventional path variables. Provider credentials stay outside.
    environment = {key: os.environ[key] for key in ('PATH', 'HOME', 'LANG', 'XDG_RUNTIME_DIR') if key in os.environ}
    with _serial():
        code = run(command, log, environment=environment, cwd=work)
    output = data/'result'
    completed = any(line.startswith('COMPLETE>') and 'output=/data/result' in line
                    for line in log.read_text(encoding='utf-8', errors='replace').splitlines())
    if code or not completed or not output.is_dir():
        raise ValueError('MSBio did not complete the selected native job. See the retained MSBio diagnostic.')
    return output, options, inventory


def package_results(destination, result):
    paths = []
    for path in sorted(result.rglob('*')):
        cancellation_checkpoint()
        if path.is_symlink() or not path.resolve().is_relative_to(result):
            raise ValueError('MSBio output contains a nonportable path.')
        if path.is_file():
            paths.append(path)
    archive(destination, result, paths)


def discover(function=None):
    resources = entries(library())
    if not resources or function not in (None, FUNCTION):
        return dict(package=PACKAGE, version=None, functions=[])
    version = resources[0]['version'] if len(resources) == 1 else None
    if function is None:
        return dict(package=PACKAGE, version=version, functions=[dict(name=FUNCTION)])
    fields = [
        ('input', 'string', None, (), 'file'),
        ('resource_id', 'string', None, tuple(row['id'] for row in resources), None),
        ('input_format', 'string', 'csv', FORMATS, None),
        ('one_list', 'boolean', False, (), None),
        ('skip_convert', 'boolean', False, (), None),
        ('source_tax_id', 'string', None, (), None), ('target_tax_id', 'string', None, (), None),
        ('id_type', 'string', None, ID_TYPES, None),
        ('min_overlap', 'integer', None, (), None), ('min_enrichment', 'number', None, (), None),
        ('p_cutoff', 'number', None, (), None),
    ]
    rows = [dict(name=name, kind=kind, annotation='', required=name == 'input',
                 default_known=default is not None, default=default, default_label=str(default), choices=list(choices),
                 **({'input_kind': adapter} if adapter else {}))
            for name, kind, default, choices, adapter in fields]
    return dict(package=PACKAGE, version=version, functions=[dict(name=FUNCTION, parameters=rows, limitation=None,
        signature='sms.sh [options] input', description='Run official MSBio for Transcription Factor Targets.')])


def direct(request, stage, output_dir, entry):
    """Deliver native files through the established CLI Native Functions layout."""
    if set(request['inputs']) != {'input'} or request['outputs'] or request['function'] != FUNCTION:
        raise ValueError('Select a managed MSBio input file and native parameters.')
    parameters = dict(request['parameters'])
    if parameters.keys() - set(PARAMETERS):
        raise ValueError('Unknown native MSBio parameter.')
    binding = request['inputs']['input']
    if binding['adapter'] == 'file':
        path = Path(binding['path'])
    else:
        raise ValueError('Select a compatible native MSBio input file.')
    parameters.pop('resource_id', None)
    objects = stage/'objects'
    objects.mkdir()
    log = output_dir.parent/f'.{output_dir.name}-msbio.log'
    output, options, inventory = execute(entry, path, stage/'job', parameters, log=log, direct_call=True)
    package_results(objects/'msbio-results.zip', output)
    effective = dict(resource_id=entry['id'], version=entry['version'], database=inventory['database_version'],
                     parameters=parameters, option=options, background=inventory['background'])
    write(objects/'msbio-provenance.json', effective)
    write(stage/'execution.json', dict(effective, native_output_type='CLI.no_return_value',
        native_execution='succeeded', implementation=entry['files']))
    value = dict(return_value=dict(type='CLI.no_return_value', encoding='json', value=None),
        modified_inputs={}, produced_files=[dict(name=item, file=item) for item in
        ('msbio-results.zip', 'msbio-provenance.json')])
    write(stage/'result.json', value)
    write(stage/'preview.json', value)
