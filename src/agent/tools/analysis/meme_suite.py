"""Pinned MEME Suite invocation and scientific file readers."""
import csv
import json
import math
import os
from pathlib import Path
import re
from shutil import copyfile
from time import monotonic
from zipfile import ZipFile, ZIP_DEFLATED

from agent.tools._cancellation import cancellation_checkpoint
from agent.tools._native_process import NativeExecutionError, run

PACKAGE = 'MEME Suite'
VERSION = '5.5.9'
TOOLS = ('xstreme', 'sea', 'tomtom')
FUNCTIONS = (*TOOLS, 'iupac2meme')
XSTREME = {
    'order': (int, 2), 'seed': (int, 0), 'minw': (int, 6), 'maxw': (int, 15), 'evt': (float, .05),
    'meme-nmotifs': (int, None), 'streme-nmotifs': (int, None), 'meme-evt': (float, None),
    'streme-evt': (float, None), 'meme-mod': (str, 'zoops'),
    'mea-only': (bool, False), 'fimo-skip': (bool, False), 'no-pgc': (bool, False),
}
SEA = {
    'order': (int, 2), 'seed': (int, 0), 'thresh': (float, 10), 'hofract': (float, .1),
    'motif-pseudo': (float, .1), 'pvalue': (bool, False), 'qvalue': (bool, False),
    'noseqs': (bool, False), 'no-pgc': (bool, False),
}
DISTANCES = ('allr', 'ed', 'kullback', 'pearson', 'sandelin', 'blic1', 'blic5', 'llr1', 'llr5')
TOMTOM = {'thresh': (float, .5), 'evalue': (bool, False), 'png': (bool, False), 'eps': (bool, False),
          'dist': (str, 'ed'), 'min-overlap': (int, 1), 'motif-pseudo': (float, .1),
          'internal': (bool, False), 'norc': (bool, False), 'incomplete-scores': (bool, False),
          'no-ssc': (bool, False)}
OPTIONS = dict(xstreme=XSTREME, sea=SEA, tomtom=TOMTOM)
INPUTS = {
    'xstreme': {'p': True, 'm': False, 'n': False, 'bfile': False},
    'sea': {'p': True, 'm': True, 'n': False, 'bfile': False},
    'tomtom': {'query': True, 'target': True, 'bfile': False},
}


def runtime():
    directory = os.environ.get('AGENT_MEME_BIN')
    if directory is None:
        from .sequence_prediction import library
        directory = library().root.parent / 'runtimes' / ('meme-' + VERSION + '-qualified') / 'bin'
    directory = Path(directory).resolve()
    if not all((directory / name).is_file() and os.access(directory / name, os.X_OK)
               for name in (*TOOLS, 'meme', 'streme', 'fimo')):
        raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE', f'Provision MEME Suite {VERSION} and set AGENT_MEME_BIN.')
    return directory


def utility(bin_dir, name):
    private = bin_dir.parent / 'libexec' / ('meme-' + VERSION) / name
    path = private if private.is_file() else bin_dir / name
    if not path.is_file() or not os.access(path, os.X_OK):
        raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE', 'Missing native MEME Suite utility ' + name)
    return path


def environment(bin_dir):
    # XSTREME uses native helpers. Prepend the isolated runtime and pass through
    # the supervisor's CPU/thread limits without exporting provider credentials.
    names = ('LANG', 'LC_ALL', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')
    return dict({key: os.environ[key] for key in names if key in os.environ},
                PATH=os.pathsep.join((str(bin_dir), '/usr/bin', '/bin')))


def versions(bin_dir, directory, names=('xstreme', 'meme', 'streme', 'sea', 'tomtom', 'fimo')):
    result = {}
    for name in names:
        log = directory / (name + '-version.log')
        command = [str(bin_dir / name), '-version' if name == 'meme' else '--version']
        status = run(command, log, cwd=directory, environment=environment(bin_dir))
        version = log.read_text().strip()
        if status or not re.search(r'(?<![\d.])' + re.escape(VERSION) + r'(?![\d.])', version):
            raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE',
                f'{name} does not report the qualified MEME Suite {VERSION}.')
        result[name] = dict(path=str(bin_dir / name), version=version, command=command)
    return result


def settings(tool, parameters, *, direct_call=False):
    options = OPTIONS[tool]
    if parameters.keys() - options.keys():
        raise ValueError('Choose only supported native options for ' + tool)
    arguments = []
    for key, value in parameters.items():
        kind, _ = options[key]
        if direct_call:
            # Keep switches and single safe argv operands unambiguous.
            if ((kind is bool and type(value) is not bool) or
                    (kind is not bool and type(value) not in (float,int) and
                     (not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9_.+][A-Za-z0-9_.+-]*', value)))):
                raise ValueError('Expected a single CLI value for ' + key)
        elif (kind is float and (type(value) not in (float, int) or not math.isfinite(value) or value < 0)
                or kind is not float and type(value) is not kind
                or kind is int and value < 0):
            raise ValueError('Invalid native value for ' + key)
        if not direct_call and key == 'meme-mod' and value not in ('oops', 'zoops', 'anr'):
            raise ValueError('Choose a native MEME site distribution.')
        if not direct_call and key == 'dist' and value not in DISTANCES:
            raise ValueError('Choose a native Tomtom distance.')
        flag = ('-' if tool == 'tomtom' else '--') + key
        if kind is bool:
            if value:
                arguments.append(flag)
        else:
            arguments.extend((flag, str(value)))
    return arguments


def invoke(bin_dir, tool, directory, inputs, parameters, *, output='native', direct_call=False):
    """All argv file operands use fixed names inside the private work directory."""
    flags = settings(tool, parameters, direct_call=direct_call)
    spec = INPUTS[tool]
    if inputs.keys() - spec.keys() or any(needed and key not in inputs for key, needed in spec.items()):
        raise ValueError('Supply the required managed input files for ' + tool)
    if any(not re.fullmatch(r'[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*', val)
           or any(part in ('.', '..') or part.startswith('-') for part in val.split('/'))
           for val in (*inputs.values(), output)):
        raise ValueError('Native operands require fixed managed relative paths.')
    prefix = '-' if tool == 'tomtom' else '--'
    argv = [str(bin_dir / tool), prefix + 'o', output, *flags]
    if tool == 'tomtom':
        if 'bfile' in inputs:
            argv.extend(('-bfile', inputs['bfile']))
        argv.extend((inputs['query'], inputs['target']))
    else:
        for key in spec:
            if key in inputs:
                argv.extend(('--' + key, inputs[key]))
    log = directory / (output + '.log')
    start = monotonic()
    status = run(argv, log, cwd=directory, environment=environment(bin_dir))
    receipt = dict(argv=argv, cwd=str(directory), return_code=status, seconds=monotonic()-start,
                   log=log.name, output=output)
    (directory / (output + '-execution.json')).write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


def html_data(path):
    """Read the native embedded JSON without executing report JavaScript."""
    source = path.read_text(encoding='utf-8')
    match = re.search(r'\bvar\s+data\s*=\s*\{', source)
    if match is None:
        raise ValueError('Native report lacks its structured JSON data.')
    return json.JSONDecoder().raw_decode(source, match.end() - 1)[0]


def observe_xstreme(output, receipt, parameters):
    """Interpret observed XSTREME program exits and explicit native switches."""
    disabled = []
    if parameters.get('mea-only') or parameters.get('meme-nmotifs') == 0:
        disabled.append('meme')
    if parameters.get('mea-only') or parameters.get('streme-nmotifs') == 0:
        disabled.append('streme')
    if parameters.get('fimo-skip'):
        disabled.append('fimo')
    report, errors = None, []
    try:
        report = html_data(output / 'xstreme.html')
        programs = report['programs']
        if not isinstance(programs, list) or not programs:
            raise ValueError('No recorded native program states')
        states = [dict(name=row['name'], return_code=row['status'], timed_out=row['oot'])
                  for row in programs]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        states = []
        errors.append('XSTREME report unavailable: ' + type(exc).__name__)
        report = None
    failures = [row['name'] for row in states if row['return_code'] or row['timed_out']]
    status = 'failed' if receipt['return_code'] else 'partial' if failures or errors else 'succeeded'
    observed = dict(status=status, programs=states, disabled=disabled, component_failures=failures, diagnostics=errors)
    if report is not None:
        observed['reported_motifs'] = len(report.get('motifs', ()))
    return observed, report


def native_tsv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        rows = csv.DictReader((line for line in stream if line.strip() and not line.startswith('#')), delimiter='\t')
        for row in rows:
            yield {key: value.strip() if isinstance(value, str) else value for key, value in row.items()}


def matrices(path, *, alternate_identity=False):
    """Read native DNA motif matrices. Values and native IDs are preserved."""
    motifs = {}
    current = None
    dna = False
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if re.match(r'^ALPHABET\s*=\s*ACGT\s*$', line):
                dna = True
            if line.startswith('MOTIF '):
                _, native_id, *label = line.strip().split(maxsplit=2)
                alt = label[0].split('\t', 1)[0] if label else ''
                current = alt if alternate_identity and alt else native_id
                if current in motifs:
                    raise ValueError(f'Duplicate native motif identity {current}.')
                motifs[current] = {'name': alt, 'id': native_id}
            if current is not None and line.startswith('letter-probability matrix:'):
                columns = dict(re.findall(r'(\w+)\s*=\s*(\S+)', line))
                width = int(columns['w'])
                probabilities = [tuple(map(float, next(stream).split())) for _ in range(width)]
                if (not dna or not width or int(columns['alength']) != 4
                        or any(len(position) != 4 or not math.isclose(sum(position), 1, abs_tol=.002)
                               or any(not 0 <= value <= 1 for value in position) for position in probabilities)):
                    raise ValueError('Expected ACGT probability matrices in native MEME format.')
                motifs[current].update(width=width, matrix=probabilities, matrix_e_value=columns.get('E'), matrix_score=columns.get('S'),
                                       matrix_sites=columns.get('nsites'))
            if current is not None and line.startswith('URL '):
                motifs[current]['url'] = line.strip()[4:]
    return {key: value for key, value in motifs.items() if 'matrix' in value}


def archive(destination, root, files):
    with ZipFile(destination, 'x', compression=ZIP_DEFLATED, compresslevel=3) as output:
        for path in files:
            cancellation_checkpoint()
            if path.is_symlink() or not path.is_file():
                raise ValueError('Native output contains a nonportable file.')
            output.write(path, path.relative_to(root))


def convert_iupac(bin_dir, directory, motifs, destination, *, numseqs=20, pseudo=0.0, direct_call=False):
    """Run native consensus conversion, retaining separate ordered motif IDs."""
    if direct_call:
        if any(type(val) not in (int, float) for val in (numseqs, pseudo)):
            raise ValueError('Expected numeric conversion options')
    elif type(numseqs) is not int or numseqs < 1 or type(pseudo) not in (int, float) or not math.isfinite(pseudo) or pseudo < 0:
        raise ValueError('Supply a positive native site count and a finite nonnegative pseudocount.')
    if (not motifs or len({name for name, _ in motifs}) != len(motifs)
            or any(not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', name)
                   or not re.fullmatch(r'[A-Za-z]+' if direct_call else r'[ACGTRYSWKMBDHVN]+', motif) for name, motif in motifs)):
        raise ValueError('Supply distinct query identifiers and nonempty IUPAC DNA consensus strings.')
    converter = utility(bin_dir, 'iupac2meme')
    argv = [str(converter), '-dna', '-nosort', '-named', '-numseqs', str(numseqs), '-pseudo', str(pseudo)]
    for name, motif in motifs:
        argv.extend((motif, name))
    log = directory / 'iupac2meme.log'
    code = run(argv, log, cwd=directory, environment=environment(bin_dir), stdout_path=destination)
    if code or list(matrices(destination)) != [name for name, _ in motifs]:
        raise ValueError('Native iupac2meme did not return every requested query matrix.')
    from agent.tools._file_identity import file_closure
    return dict(executable=file_closure([converter.resolve()])[0], argv=argv, return_code=code,
                pseudocount=pseudo, assumed_site_count=numseqs, background='uniform DNA')


def discover(function=None):
    if function is None:
        return dict(package=PACKAGE, version=VERSION, functions=[dict(name=name) for name in FUNCTIONS])
    if function == 'iupac2meme':
        rows = [dict(name=name, kind=kind, annotation='', required=required,
                     default_known=not required, default=default, default_label=str(default), choices=[])
                for name, kind, required, default in (
                    ('consensus', 'list', True, None), ('names', 'list', False, None),
                    ('numseqs', 'integer', False, 20), ('pseudo', 'number', False, 0.0))]
        return dict(package=PACKAGE, version=VERSION, functions=[dict(name=function, parameters=rows,
            signature='iupac2meme -dna [options] <consensus>+', description='Convert IUPAC DNA queries to native MEME motifs.',
            limitation=None)])
    if function not in TOOLS:
        return dict(package=PACKAGE, version=VERSION, functions=[])
    kinds = {bool: 'boolean', int: 'integer', float: 'number', str: 'string'}
    rows = [dict(name=key, kind='string', annotation='', input_kind='file', required=required,
                 default_known=False, choices=[], help='Select a managed native input file.')
            for key, required in INPUTS[function].items()]
    rows.extend(dict(name=key, kind=kinds[kind], annotation='', required=False,
                     default_known=default is not None, default=default, default_label=str(default),
                     choices=['oops', 'zoops', 'anr'] if key == 'meme-mod' else list(DISTANCES) if key == 'dist' else [],
                     help='Native ' + key + ' option.')
                for key, (kind, default) in OPTIONS[function].items())
    return dict(package=PACKAGE, version=VERSION, functions=[dict(name=function, parameters=rows,
        signature=function + ' [native options]', description='Direct MEME Suite ' + function + ' invocation.',
        limitation=None)])


def direct(request, stage, output_dir):
    """Publish native files with the ordinary Native Functions object layout."""
    from .sequence_prediction import write
    tool = request['function']
    work, objects = stage / 'work', stage / 'objects'
    work.mkdir()
    objects.mkdir()
    if tool == 'iupac2meme':
        if request['inputs'] or request['outputs']:
            raise ValueError('Pass IUPAC consensus strings to the native conversion interface.')
        parameters = dict(request['parameters'])
        queries = parameters.pop('consensus')
        names = parameters.pop('names', None)
        if not isinstance(queries, list) or not all(isinstance(query, str) for query in queries):
            raise ValueError('Supply a list of IUPAC consensus strings.')
        if names is None:
            names = [f'query-{i}' for i in range(1, len(queries) + 1)]
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names) or len(names) != len(queries):
            raise ValueError('Supply one distinct motif name for each query.')
        receipt = convert_iupac(runtime(), work, list(zip(names, queries)),
                                objects / 'query.meme', direct_call=True, **parameters)
        write(stage / 'execution.json', dict(receipt, native_output_type='CLI.no_return_value',
                                            native_execution='succeeded', version=VERSION))
        value = dict(return_value=dict(type='CLI.no_return_value', encoding='json', value=None),
                     modified_inputs={}, produced_files=[dict(name='Native MEME query matrices', file='query.meme')])
        write(stage / 'result.json', value)
        write(stage / 'preview.json', value)
        return
    if tool not in TOOLS or request['outputs']:
        raise ValueError('Select a supported MEME Suite interface with a managed result directory.')
    if request['inputs'].keys() - INPUTS[tool].keys():
        raise ValueError('Select only supported managed file inputs.')
    inputs = {}
    for key, binding in request['inputs'].items():
        if binding['adapter'] == 'file':
            path = Path(binding['path'])
        else:
            raise ValueError('Supply native file operands as managed files.')
        name = key + ('.fasta' if key in ('p', 'n') else '.bfile' if key == 'bfile' else '.meme')
        copyfile(path, work / name)
        inputs[key] = name
    bin_dir = runtime()
    version = versions(bin_dir, work, (tool,))
    receipt = invoke(bin_dir, tool, work, inputs, request['parameters'], direct_call=True)
    copyfile(work / receipt['log'], output_dir / 'native.log')
    native_status = {'status': 'succeeded' if receipt['return_code'] == 0 else 'failed'}
    if tool == 'xstreme':
        native_status, _ = observe_xstreme(work / receipt['output'], receipt, request['parameters'])
    receipt.update(version=version, native_output_type='CLI.no_return_value',
                   native_execution=native_status['status'], native_status=native_status)
    write(stage / 'execution.json', receipt)
    output = work / receipt['output']
    paths = sorted(path for path in output.rglob('*') if not path.is_dir())
    if receipt['return_code']:
        message = f'Native {tool} exited with status {receipt["return_code"]}. See native.log.'
        copyfile(stage / 'execution.json', output_dir / 'execution.json')
        write(output_dir / 'failure.json', dict(message=message, native_execution='failed'))
        if paths:
            archive(output_dir / 'unpublished-native-report.zip', work, paths)
        raise ValueError(message)
    archive(objects / 'native-report.zip', work, [*paths, *(work / value for value in inputs.values()),
                                                work / receipt['log'], work / 'native-execution.json'])
    produced = [dict(name='Native report and available assets' if native_status['status'] == 'partial'
                     else 'Complete native report and assets', file='native-report.zip')]
    for name in ('xstreme.tsv', 'xstreme.txt', 'sea.tsv', 'tomtom.tsv', 'tomtom.xml'):
        path = output / name
        if path.is_file():
            copyfile(path, objects / name)
            produced.append(dict(name=name, file=name))
    value = dict(return_value=dict(type='CLI.no_return_value', encoding='json', value=None),
                 modified_inputs={}, produced_files=produced)
    write(stage / 'result.json', value)
    write(stage / 'preview.json', dict(value, native_status=native_status))
