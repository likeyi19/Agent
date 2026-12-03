"""Original-interval overlap and empirical GWAS enrichment statistics."""
from pathlib import Path
import subprocess

from agent.schemas.verification_authority import digest


def write_bed(path, rows):
    with Path(path).open('w', encoding='utf-8') as stream:
        for row in sorted(rows):
            stream.write('\t'.join(map(str, row)) + '\n')


def overlaps(intervals, snps, *, details=False):
    if not intervals.stat().st_size or not snps.stat().st_size:
        return
    command = ['bedtools', 'intersect', '-sorted', '-nonamecheck', '-a', str(intervals), '-b', str(snps)]
    command.extend(['-wa', '-wb'] if details else ['-u'])
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True, encoding='utf-8') as process:
        try:
            for line in process.stdout:
                yield line.rstrip('\n').split('\t')
        finally:
            process.stdout.close()
        if process.wait():
            raise ValueError('Native bedtools intersect failed.')


def estimate(background_total, background_hits, target_total, observed, permutations, seed, test_id):
    import numpy as np

    if not (0 <= background_hits <= background_total and 0 <= observed <= target_total):
        raise ValueError('Overlap counts exceed the measured population.')
    if type(permutations) is not int or permutations < 1 or type(seed) is not int or seed < 0:
        raise ValueError('Specify a positive permutation count and a nonnegative integer seed.')
    result = dict(N=background_total, K=background_hits, n=target_total, O=observed, B=permutations,
                  expected=None, fold_enrichment=None, fold_status='not_tested', empirical_p=None, bh_p=None)
    status = ('empty_background' if not background_total else 'empty_target' if not target_total else
              'target_exceeds_background' if target_total > background_total else 'tested')
    if status != 'tested':
        return dict(result, statistical_status=status, stream_id=None), []
    stream_id = digest(['gwas-hypergeometric-pcg64-v1', seed, test_id])
    rng = np.random.Generator(np.random.PCG64(int(stream_id, 16)))
    counts = rng.hypergeometric(background_hits, background_total - background_hits, target_total, size=permutations)
    expected = float(counts.mean())
    return dict(result, statistical_status=status, stream_id=stream_id, expected=expected,
                fold_enrichment=observed / expected if expected else None,
                fold_status='finite' if expected else 'infinite' if observed else 'undefined',
                empirical_p=(1 + int(np.count_nonzero(counts >= observed))) / (permutations + 1)), counts.tolist()


def adjust(rows):
    from statsmodels.stats.multitest import multipletests

    valid = sorted((row for row in rows if row['empirical_p'] is not None), key=lambda row: row['test_id'])
    family = [row['test_id'] for row in valid]
    family_id = digest(['fdr_bh', family])
    if valid:
        corrected = multipletests([row['empirical_p'] for row in valid], method='fdr_bh')[1]
        for row, value in zip(valid, corrected):
            row.update(bh_p=float(value), bh_family_id=family_id, bh_family_size=len(family))
    return dict(method='fdr_bh', id=family_id, test_ids=family, size=len(family))
