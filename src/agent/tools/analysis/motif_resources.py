"""Qualify a native derived representation of an installed PFM collection."""
from contextlib import contextmanager
import fcntl
import math
from pathlib import Path
import re
from shutil import copyfile
import tempfile
from time import monotonic

from agent.schemas.verification_authority import digest
from agent.tools._file_identity import pins as file_pins, file_sha256
from agent.tools._native_process import run
from . import meme_suite
from .sequence_prediction import read, write


def pfm_matrices(path):
    with Path(path).open(encoding='utf-8') as stream:
        name, rows = None, {}
        for line in stream:
            if not line.strip():
                continue
            if line.startswith('>'):
                if name is not None:
                    yield name, rows
                name, rows = line[1:].split(maxsplit=1)[0], {}
                continue
            match = re.fullmatch(r'\s*([ACGT])\s*\[([\d\s]+)\]\s*', line)
            if name is None or match is None or match[1] in rows:
                raise ValueError('The registered PFM must use bundled JASPAR ACGT count rows.')
            rows[match[1]] = tuple(map(int, match[2].split()))
        if name is not None:
            yield name, rows


def validate_conversion(pfm, converted):
    source = list(pfm_matrices(pfm))
    motifs = meme_suite.matrices(converted)
    if not source or [key for key, _ in source] != list(motifs):
        raise ValueError('Native conversion did not preserve exact ordered motif accessions and versions.')
    for key, rows in source:
        expected = motifs[key]
        if set(rows) != set('ACGT') or {len(row) for row in rows.values()} != {expected['width']}:
            raise ValueError('Native conversion did not preserve motif alphabet or width.')
        for counts, probabilities in zip(zip(*(rows[base] for base in 'ACGT')), expected['matrix']):
            total = sum(counts)
            if not total or any(not math.isclose(count / total, value, abs_tol=.000001)
                                for count, value in zip(counts, probabilities)):
                raise ValueError('Native probabilities differ from the PFM and zero-pseudocount convention.')
    return len(motifs)


@contextmanager
def conversion_lock(path):
    from agent.tools._cancellation import cancellation_checkpoint
    from time import sleep

    with path.open('a') as stream:
        while True:
            cancellation_checkpoint()
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                sleep(.2)
            else:
                break
        yield


def prepare(library, entry, bin_dir, destination):
    start = monotonic()
    resource = library.check(entry)
    pfm = resource['pfm']['path']
    executable = meme_suite.utility(bin_dir, 'jaspar2meme')
    converter_pin, = file_pins([executable.resolve()])
    cache_id = digest(dict(resource_id=entry['id'], version=meme_suite.VERSION, converter=converter_pin['sha256'],
                           format='JASPAR bundled ACGT with zero pseudocount'))
    base = library.root.parent / 'references' / 'motifs' / 'meme-format'
    base.mkdir(exist_ok=True, parents=True)
    root = base / cache_id
    with conversion_lock(base / (cache_id + '.lock')):
        cached = root.is_dir()
        if not cached:
            with tempfile.TemporaryDirectory(dir=base) as work:
                stage = Path(work) / 'publish'
                stage.mkdir()
                copyfile(pfm, stage / 'collection.pfm')
                command = [str(executable), '-bundle', '-pseudo', '0', 'collection.pfm']
                result = stage / 'known.meme'
                status = run(command, stage / 'conversion.log', cwd=stage, stdout_path=result,
                             environment=meme_suite.environment(bin_dir))
                if status:
                    copyfile(stage / 'conversion.log', destination / 'conversion.log')
                    raise ValueError(f'Native jaspar2meme exited with status {status}. See conversion.log.')
                count = validate_conversion(stage / 'collection.pfm', result)
                (stage / 'collection.pfm').unlink()
                write(stage / 'conversion.json', dict(resource_id=entry['id'], version=meme_suite.VERSION,
                    converter=converter_pin, argv=command, pfm_sha256=resource['pfm']['sha256'],
                    output_sha256=file_sha256(result), diagnostics_sha256=file_sha256(stage / 'conversion.log'),
                    motif_count=count, alphabet='ACGT', pseudocount=0))
                stage.rename(root)
        receipt = read(root / 'conversion.json')
        if (receipt['resource_id'] != entry['id'] or receipt['converter'] != converter_pin
                or receipt['pfm_sha256'] != resource['pfm']['sha256']
                or receipt['output_sha256'] != file_sha256(root / 'known.meme')
                or receipt['diagnostics_sha256'] != file_sha256(root / 'conversion.log')):
            raise ValueError('Installed derived motif representation changed.')
        copyfile(root / 'known.meme', destination / 'known.meme')
        copyfile(root / 'conversion.log', destination / 'conversion.log')
    return dict(receipt, cached=cached, seconds=monotonic() - start)
