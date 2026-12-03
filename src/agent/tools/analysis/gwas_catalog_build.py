"""Build a read-only GWAS Catalog index from the complete official archive."""
from collections import defaultdict
from contextlib import closing, contextmanager
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile
import argparse
import csv
import json
import re
import sqlite3
import zlib

from agent.tools._file_identity import file_closure, snapshots, unchanged
from . import gwas_catalog as catalog
from .motif_inputs import open_input

RS = re.compile(r'rs[1-9][0-9]*', re.IGNORECASE)
RS_TOKEN = re.compile(r'(?<!\w)rs[1-9][0-9]*(?!\w)', re.IGNORECASE)
COMPOUND = re.compile(r'\b(?:haplotype|interaction)\b|\s+[x×]\s+', re.IGNORECASE)
SEPARATORS = re.compile(r'[;,|×]|\s+x\s+', re.IGNORECASE)
NON_SNP = frozenset(('indel', 'insertion', 'deletion', 'copy_number_variation', 'copy_number_variant',
                     'inframe_insertion', 'inframe_deletion', 'frameshift_variant', 'microsatellite',
                     'mnv', 'multi_nucleotide_variant', 'structural_variant'))
COLUMNS = frozenset(('DISEASE/TRAIT', 'MAPPED_TRAIT', 'MAPPED_TRAIT_URI', 'CHR_ID', 'CHR_POS', 'SNPS',
                     'SNP_ID_CURRENT', 'P-VALUE', 'STUDY ACCESSION'))
TABLES = '''
CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE trait(id TEXT PRIMARY KEY, label TEXT NOT NULL, uri TEXT,
    association_count INTEGER NOT NULL DEFAULT 0, study_count INTEGER NOT NULL DEFAULT 0, locus_count INTEGER NOT NULL DEFAULT 0);
CREATE TABLE name(trait_id TEXT NOT NULL, normalized TEXT NOT NULL, kind TEXT NOT NULL,
    PRIMARY KEY(trait_id, normalized, kind)) WITHOUT ROWID;
CREATE TABLE edge(parent TEXT NOT NULL, child TEXT NOT NULL, PRIMARY KEY(parent, child)) WITHOUT ROWID;
CREATE TABLE ancestry(parent TEXT NOT NULL, child TEXT NOT NULL, PRIMARY KEY(parent, child)) WITHOUT ROWID;
CREATE TABLE association(id INTEGER PRIMARY KEY, study TEXT, variant_id TEXT, status TEXT NOT NULL,
    contig TEXT, start INTEGER, pvalue REAL, original BLOB NOT NULL,
    CHECK ((status='mapped') = (contig IS NOT NULL AND start IS NOT NULL)),
    CHECK (start IS NULL OR (start >= 0 AND start < 2147483647)));
CREATE TABLE association_trait(trait_id TEXT NOT NULL REFERENCES trait(id),
    association_id INTEGER NOT NULL REFERENCES association(id),
    PRIMARY KEY(trait_id, association_id)) WITHOUT ROWID;
CREATE INDEX name_lookup ON name(normalized, trait_id);
'''


@contextmanager
def open_associations(path):
    with ZipFile(path) as archive:
        names = [name for name in archive.namelist() if Path(name).suffix == '.tsv' and not name.startswith('__MACOSX/')]
        if len(names) != 1:
            raise ValueError('Expected the complete single-TSV ontology-annotated Catalog archive.')
        with archive.open(names[0]) as raw, TextIOWrapper(raw, encoding='utf-8-sig', newline='') as stream:
            yield stream


def ontology_id(value):
    local = value.strip().rstrip('/').rsplit('/', 1)[-1].rsplit('#', 1)[-1]
    if re.fullmatch(r'efo:EFO_\d+', local, flags=re.IGNORECASE):
        local = local.split(':', 1)[1]
    return local.replace('_', ':', 1) if re.fullmatch(r'[^_:]+_[A-Za-z]*\d+', local) else local


def terms(path, version):
    stanza = defaultdict(list)
    found = False
    with open_input(path) as stream:
        for line in stream:
            if line.startswith('data-version:'):
                found = '/' + version + '/' in line or line.split(': ', 1)[1].strip() == version
            if line.startswith('['):
                if stanza and stanza.get('id') and stanza.get('name') and stanza.get('is_obsolete') != ['true']:
                    yield stanza
                stanza = defaultdict(list) if line.strip() == '[Term]' else None
            if stanza is not None and ': ' in line:
                key, value = line.rstrip('\r\n').split(': ', 1)
                stanza[key].append(value)
    if stanza and stanza.get('id') and stanza.get('name') and stanza.get('is_obsolete') != ['true']:
        yield stanza
    if not found:
        raise ValueError('Open Biological and Biomedical Ontology header does not identify the requested EFO release.')


def put_name(db, identity, value, kind):
    if value and value.strip():
        db.execute('INSERT OR IGNORE INTO name VALUES (?,?,?)', (identity, value.strip().casefold(), kind))


def put_trait(db, identity, label, uri=None):
    db.execute('INSERT OR IGNORE INTO trait(id,label,uri) VALUES (?,?,?)', (identity, label or identity, uri))
    if uri:
        db.execute('UPDATE trait SET uri=? WHERE id=? AND uri IS NULL', (uri, identity))
    for value, kind in ((identity, 'id'), (identity.replace(':', '_', 1), 'id'), (label, 'label'), (uri, 'uri')):
        put_name(db, identity, value, kind)


def install_ontology(db, path, version, mappings):
    for term in terms(path, version):
        original_id, label = term['id'][0], term['name'][0]
        identity = ontology_id(original_id)
        put_trait(db, identity, label)
        if original_id != identity:
            put_name(db, identity, original_id, 'ontology_id_alias')
        for synonym in term.get('synonym', ()):
            match = re.match(r'^"((?:[^"\\]|\\.)*)"\s+(EXACT|BROAD|NARROW|RELATED)', synonym)
            if match:
                put_name(db, identity, re.sub(r'\\(["\\])', r'\1', match[1]), 'ontology_' + match[2].lower())
        db.executemany('INSERT OR IGNORE INTO edge VALUES (?,?)',
                       ((ontology_id(parent.split()[0]), identity) for parent in term.get('is_a', ())))
    with open_input(mappings) as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        if not {'EFO URI', 'EFO term', 'Disease trait'} <= set(reader.fieldnames or ()):
            raise ValueError('Unsupported official GWAS trait-mapping table.')
        for row in reader:
            if row['EFO URI']:
                identity = ontology_id(row['EFO URI'])
                put_trait(db, identity, row['EFO term'], row['EFO URI'])
                put_name(db, identity, row['Disease trait'], 'official_reported_mapping')


def current_variant(row):
    current = row['SNP_ID_CURRENT'].strip()
    if re.fullmatch(r'[1-9][0-9]*', current):
        current = 'rs' + current
    reported = row['SNPS'].strip()
    return current.lower() if RS.fullmatch(current) else reported or None


def normalized_contig(value):
    name = re.sub(r'^chr', '', value, count=1, flags=re.IGNORECASE)
    if re.fullmatch(r'[0-9]+', name):
        number = int(name)
        return 'chr' + str(number) if number > 0 else None
    if name.upper() in ('X', 'Y', 'M', 'MT'):
        return 'chr' + ('M' if name.upper() == 'MT' else name.upper())
    if re.fullmatch(r'(?:(?:Un|[0-9]+|[XY])_[A-Za-z0-9_.]+|[A-Z]{2}_[0-9]+(?:\.[0-9]+)?)', name):
        return 'chr' + name if value.lower().startswith('chr') else name
    return None


def mapped_locus(row):
    snps, strongest = row['SNPS'].strip(), row.get('STRONGEST SNP-RISK ALLELE', '').strip()
    if (COMPOUND.search(snps) or COMPOUND.search(strongest) or SEPARATORS.search(snps)
            or len(RS_TOKEN.findall(snps)) > 1 or len(RS_TOKEN.findall(strongest)) > 1):
        return 'compound', None, None
    context = row.get('CONTEXT', '').strip().casefold().replace(' ', '_')
    if (context in NON_SNP or row.get('CNV', '').strip().casefold() in ('y', 'yes', 'true', '1')
            or re.fullmatch(r'(?:chr)?[A-Za-z0-9_.]+:[0-9]+:(?:I|D|INS|DEL)', snps, re.IGNORECASE)):
        return 'reported_non_snp', None, None
    chrom, position = row['CHR_ID'].strip(), row['CHR_POS'].strip()
    if not chrom or not position:
        return 'missing_coordinates', None, None
    raw_contigs, raw_positions = (SEPARATORS.split(value) for value in (chrom, position))
    contigs = {normalized_contig(value.strip()) for value in raw_contigs}
    positions = {int(value.strip()) if re.fullmatch(r'[0-9]{1,10}', value.strip()) else None for value in raw_positions}
    if len(contigs) > 1 or len(positions) > 1:
        return 'ambiguous_coordinates', None, None
    contig, start = contigs.pop(), positions.pop()
    if contig is None or start is None or not 0 < start <= 2147483647:
        return 'malformed_coordinates', None, None
    return 'mapped', contig, start - 1


def ingest_associations(db, path):
    with open_associations(path) as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        if not COLUMNS <= set(reader.fieldnames or ()) or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError('Catalog archive lacks unique required association columns.')
        for index, row in enumerate(reader, 1):
            if None in row or None in row.values():
                raise ValueError(f'Catalog association row {index} does not match the archive header.')
            status, contig, start = mapped_locus(row)
            raw_p = row['P-VALUE'].strip()
            pvalue = float(raw_p) if raw_p else None
            if pvalue is not None and not 0 <= pvalue <= 1:
                raise ValueError(f'Unexpected Catalog P-value at association row {index}.')
            compressed = zlib.compress(json.dumps(row, ensure_ascii=False, separators=(',', ':')).encode(), level=1)
            db.execute('INSERT INTO association VALUES (?,?,?,?,?,?,?,?)',
                       (index, row['STUDY ACCESSION'].strip() or None, current_variant(row),
                        status, contig, start, pvalue, compressed))
            uris = [value.strip() for value in row['MAPPED_TRAIT_URI'].split(',') if value.strip()]
            labels = [value.strip() for value in row['MAPPED_TRAIT'].split(',')]
            for position, uri in enumerate(uris):
                identity = ontology_id(uri)
                if not identity:
                    raise ValueError(f'Empty ontology identity at Catalog association row {index}.')
                put_trait(db, identity, labels[position] if len(labels) == len(uris) else None, uri)
                db.execute('INSERT OR IGNORE INTO association_trait VALUES (?,?)', (identity, index))


def summarize(db):
    db.executescript('''
    CREATE TEMP TABLE used_traits AS SELECT DISTINCT trait_id FROM association_trait;
    INSERT OR IGNORE INTO ancestry(parent, child)
      WITH RECURSIVE parents(parent, child) AS (
        SELECT edge.parent, edge.child FROM edge JOIN used_traits ON edge.child=used_traits.trait_id
        UNION SELECT edge.parent, parents.child FROM edge JOIN parents ON edge.child=parents.parent)
      SELECT parent, child FROM parents WHERE parent != child;
    WITH counts AS (SELECT trait_id, COUNT(*) associations, COUNT(DISTINCT study) studies,
      COUNT(DISTINCT contig || ':' || start) loci
      FROM association_trait JOIN association ON association.id=association_id GROUP BY trait_id)
    UPDATE trait SET association_count=counts.associations, study_count=counts.studies, locus_count=counts.loci
      FROM counts WHERE trait.id=counts.trait_id;
    ANALYZE;
    ''')
    return catalog.release_counts(db)


def build(destination, paths, release):
    fields = {'release', 'archive_date', 'assembly', 'ontology_version', 'urls', 'acquired_on',
              'association_archive_sha256', 'expected_association_rows'}
    if (set(release) != fields or set(paths) != catalog.SOURCE_ROLES or paths['associations'].suffix != '.zip'
            or type(release['expected_association_rows']) is not int or release['expected_association_rows'] <= 0):
        raise ValueError('Supply the pinned complete association ZIP, matching mapping and ontology, and release metadata.')
    if destination.exists():
        raise FileExistsError(destination)
    before = snapshots(paths.values())
    pins = {row['path']: row for row in file_closure(before)}
    if pins[str(paths['associations'])]['sha256'] != release['association_archive_sha256']:
        raise ValueError('Association archive does not match the verified release checksum.')
    stage = destination.with_suffix(destination.suffix + '.part')
    with stage.open('xb'):
        pass
    with closing(sqlite3.connect(stage)) as db:
        db.execute('PRAGMA foreign_keys=ON')
        db.executescript(TABLES)
        with db:
            install_ontology(db, paths['ontology'], release['ontology_version'], paths['trait_mapping'])
            ingest_associations(db, paths['associations'])
        stats = summarize(db)
        if stats['associations'] != release['expected_association_rows']:
            raise ValueError('Association count does not match the complete release.')
        resource = dict(release, schema=catalog.SCHEMA, species='Homo sapiens', counts=stats,
                        source_files={key: pins[str(path)] for key, path in paths.items()})
        with db:
            db.executemany('INSERT INTO metadata VALUES (?,?)', ((key, json.dumps(value)) for key, value in resource.items()))
        unchanged(before)
    stage.chmod(0o444)
    stage.rename(destination)
    pin, = file_closure([destination])
    return dict(resource, index=pin)


def main():
    from agent.application.shared_resources import ScientificResourceLibrary

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path, help='JSON with original paths and verified release metadata')
    parser.add_argument('index', type=Path)
    parser.add_argument('--library', type=Path)
    config = parser.parse_args()
    spec = json.loads(config.spec.read_text())
    resource = build(config.index.resolve(), {key: Path(path).resolve() for key, path in spec['paths'].items()}, spec['release'])
    if config.library:
        resource = ScientificResourceLibrary(config.library).install(catalog.KIND, resource,
            label='NHGRI-EBI GWAS Catalog ' + resource['release'], version=resource['release'],
            provenance='Complete NHGRI-EBI association archive, main trait mapping and fixed EFO ontology',
            usage='Curated mapped association-site overlap research')
    print(json.dumps(resource, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
