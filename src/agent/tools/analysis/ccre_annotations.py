"""Strand-aware transcript starts, member overlaps and nearest-TSS evidence."""
import csv
import gzip
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote

from agent.tools._cancellation import cancellation_checkpoint

PROMOTER_BP = 2500
CLOSEST_POLICY = ('All tied nearest annotated transcript starts on the same contig; '
                  'distance is unsigned base-to-base distance from cCRE midpoint to TSS.')
GENE_FIELDS = ['gene_id', 'gene_name', 'transcript_id', 'strand', 'tss', 'distance_bp',
               'ensembl_gene_id', 'ncbi_gene_id', 'annotation_chrom']


def open_text(path):
    with open(path, 'rb') as stream:
        compressed = stream.read(2) == b'\x1f\x8b'
    return (gzip.open(path, 'rt', encoding='utf-8', newline='') if compressed
            else open(path, encoding='utf-8', newline=''))


def _attributes(text):
    if re.match(r'[^;=\s]+=', text):
        return {key: unquote(value) for item in text.split(';') if '=' in item
                for key, value in [item.split('=', 1)]}
    return dict(re.findall(r'(\S+)\s+"([^"]*)"', text))


def _stable(identifier):
    prefix, dot, version = identifier.rpartition('.')
    return prefix if dot and version.isdecimal() else identifier


def gene_identifiers(gene_id, xrefs):
    ensembl = _stable(gene_id)
    if not re.fullmatch(r'ENS[A-Z]*G[0-9]+', ensembl):
        ensembl = ''
    ncbi = next((xref.removeprefix('GeneID:') for xref in xrefs.split(',')
                 if xref.startswith('GeneID:')), '')
    return ensembl, ncbi


def transcript_starts(path):
    """Yield transcript TSSs with a gene-feature fallback for gene-only annotations."""
    genes, transcripts = {}, []
    with open_text(path) as stream:
        for number, line in enumerate(stream, 1):
            if number % 32768 == 0:
                cancellation_checkpoint()
            if line.startswith('##FASTA'):
                break
            if line.startswith('#') or not line.strip():
                continue
            fields = line.rstrip('\r\n').split('\t')
            if len(fields) != 9:
                raise ValueError('Expected a nine-column GTF or GFF gene annotation.')
            chrom, _, kind, start, end, _, strand, _, attributes = fields
            kind = kind.lower()
            if strand not in ('+', '-') or not (kind in ('gene', 'pseudogene', 'transcript', 'mrna')
                    or kind.endswith(('rna', '_gene', '_transcript'))):
                continue
            attrs = _attributes(attributes)
            tss = int(start if strand == '+' else end) - 1
            if tss < 0 or int(end) < int(start):
                raise ValueError('Invalid one-based coordinates in the gene annotation.')
            if kind in ('gene', 'pseudogene') or kind.endswith('_gene'):
                gene_id = attrs.get('ID') or attrs.get('gene_id')
                if gene_id:
                    genes[gene_id] = (chrom, tss, strand, attrs)
            else:
                for parent in (attrs.get('Parent') or attrs.get('gene_id', '')).split(','):
                    if parent:
                        transcripts.append((parent, chrom, tss, strand, attrs))
    represented = {row[0] for row in transcripts}
    entries = transcripts + [(key, chrom, tss, strand, attrs)
                              for key, (chrom, tss, strand, attrs) in genes.items() if key not in represented]
    seen = set()
    for parent, chrom, tss, strand, attrs in entries:
        gene_attrs = genes[parent][3] if parent in genes else {}
        gene_id = attrs.get('gene_id') or gene_attrs.get('gene_id') or parent.removeprefix('gene:')
        name = attrs.get('gene_name') or gene_attrs.get('gene_name') or gene_attrs.get('Name', '')
        transcript = (attrs.get('transcript_id') or attrs.get('ID', '').removeprefix('transcript:')
                      if parent in represented else '')
        xrefs = gene_attrs.get('Dbxref') or attrs.get('Dbxref', '')
        ensembl, ncbi = gene_identifiers(gene_id, xrefs)
        row = chrom, tss, strand, gene_id, name, transcript, ensembl, ncbi
        if row not in seen:
            seen.add(row)
            yield row


def annotate_members(members, annotation, directory, *, promoter):
    """Run one interval batch per species, retaining all member–TSS hits."""
    directory = Path(directory)
    loci = []
    for member in members.itertuples():
        chrom, interval = member.region.rsplit(':', 1)
        start, end = map(int, interval.split('-'))
        midpoint = (start + end) // 2
        loci.append((chrom, midpoint, midpoint + 1, member.Index))
    if not loci:
        return
    contigs = {row[0] for row in loci}
    # An assembly-bound annotation may use Ensembl's bare chromosome names.
    from collections import defaultdict
    aliases = defaultdict(set)
    def alias(chrom):
        name = chrom.removeprefix('chr')
        return 'MT' if name in ('M', 'MT') else name
    for chrom in contigs:
        aliases[alias(chrom)].add(chrom)
    starts = list(transcript_starts(annotation))
    annotated = {row[0] for row in starts}
    annotation_aliases = defaultdict(set)
    for chrom in annotated:
        annotation_aliases[alias(chrom)].add(chrom)
    annotation_rows = []
    for chrom, tss, strand, gene, name, transcript, ensembl, ncbi in starts:
        if chrom in contigs:
            locus_chrom = chrom
        else:
            key = alias(chrom)
            matching = aliases[key] - annotated
            if len(annotation_aliases[key]) != 1 or len(matching) != 1:
                continue
            locus_chrom, = matching
        if promoter:
            start, end = ((max(0, tss - PROMOTER_BP), tss) if strand == '+'
                          else (tss + 1, tss + PROMOTER_BP + 1))
        else:
            start, end = tss, tss + 1
        if start < end:
            annotation_rows.append((locus_chrom, start, end, gene, name or '.', transcript or '.', strand,
                                    tss, ensembl or '.', ncbi or '.', chrom))
    if not annotation_rows:
        return
    a, b, output = (directory / name for name in ('midpoints.bed', 'tss.bed', 'hits.tsv'))
    for path, rows in ((a, loci), (b, annotation_rows)):
        with path.open('w') as stream:
            csv.writer(stream, delimiter='\t', lineterminator='\n').writerows(sorted(rows))
    args = ['intersect', '-sorted', '-wa', '-wb'] if promoter else ['closest', '-d', '-t', 'all']
    with output.open('w') as stream:
        subprocess.run(['bedtools', *args, '-a', str(a), '-b', str(b)], stdout=stream, check=True)
    with output.open() as stream:
        for row in csv.reader(stream, delimiter='\t'):
            if row[4] in ('none', '.'):
                continue
            gene, name, transcript, strand, tss, ensembl, ncbi, annotation_chrom = row[7:15]
            yield (int(row[3]), row[0], int(row[1]), int(row[5]), int(row[6]),
                   gene, '' if name == '.' else name, '' if transcript == '.' else transcript,
                   strand, int(tss), 0 if promoter else int(row[15]),
                   '' if ensembl == '.' else ensembl, '' if ncbi == '.' else ncbi, annotation_chrom)


def bedtools_version():
    return subprocess.run(['bedtools', '--version'], check=True, capture_output=True, text=True).stdout.strip()
