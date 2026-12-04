"""Read the native Metascape TF category CSV exports without doing enrichment."""

from collections.abc import Mapping
import csv
from decimal import Decimal, InvalidOperation
import io
import math
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile

CATEGORY = 'Transcription Factor Targets'
CATEGORY_ID = '16'
RESOURCE = 'MSigDB'
QC_TABLE = ('Enrichment_QC', 'GO_Transcription_Factor_Targets.csv')
QC_LISTS_TABLE = ('Enrichment_QC', 'QC_GO_AllLists.csv')
ALL_LISTS_TABLE = ('Enrichment_GO', 'GO_AllLists.csv')
ALL_LISTS_MEMBERSHIP = ('Enrichment_GO', 'GO_membership.csv')
MAX_TABLE_BYTES = 64 * 1024**2
STATISTICS = {
    'log10_p': 'LogP', 'log10_q': 'Log(q-value)',
    'p_value': 'P-value', 'q_value': 'q-value', 'enrichment': 'Enrichment',
    'overlap_count': '#GeneInGOAndHitList', 'target_gene_count': '#GeneInGO',
    'mapped_list_count': '#GeneInHitList', 'background_gene_count': '#TotalGeneInLibrary',
}


def archive_table(archive, suffix):
    matches = [entry for entry in archive.infolist()
               if PurePosixPath(entry.filename).parts[-2:] == suffix]
    if not matches:
        return None
    if len(matches) != 1 or matches[0].file_size > MAX_TABLE_BYTES:
        raise ValueError('The archive must contain one bounded copy of each native result table.')
    with archive.open(matches[0]) as stream:
        raw = stream.read(MAX_TABLE_BYTES + 1)
    if len(raw) > MAX_TABLE_BYTES:
        raise ValueError('The native result table exceeds the import bound.')
    return raw


def _table(raw):
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline=''), strict=True)
    fields = reader.fieldnames
    if not fields or len(fields) != len(set(fields)) or not {'GO', 'Description'} <= set(fields):
        raise ValueError('Expected an unmodified Metascape CSV with native term IDs and descriptions.')
    return fields, reader


def _category(row, *, implied=False):
    category, category_id = row.get('Category'), row.get('CategoryID')
    if category == CATEGORY or category_id == CATEGORY_ID:
        if category not in (None, '', CATEGORY) or category_id not in (None, '', CATEGORY_ID):
            raise ValueError('The native category name and ID disagree.')
        return True
    return implied and not (category or category_id)


def _stat(value, field):
    if value in ('', None):
        return None
    if field in ('p_value', 'q_value'):
        try:
            probability = Decimal(value)
        except InvalidOperation as exc:
            raise ValueError(f'Invalid Metascape {field}.') from exc
        if not probability.is_finite() or not 0 <= probability <= 1:
            raise ValueError(f'Invalid Metascape {field}.')
        return value
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f'Invalid Metascape {field}.')
    if field.startswith('log10_') and number > 0:
        raise ValueError(f'Invalid sign or scale in Metascape {field}.')
    if field.endswith('_count'):
        if number < 0 or not number.is_integer():
            raise ValueError(f'Invalid Metascape {field}.')
        return int(number)
    return number


def _term(row):
    if not row['GO'] or not row['Description']:
        raise ValueError('Metascape TF results require both native term ID and description.')
    return dict(resource=RESOURCE, category=CATEGORY, category_id=CATEGORY_ID,
                term_id=row['GO'], description=row['Description'])


def _long(raw, lists):
    fields, reader = _table(raw)
    if not any(field in fields for field in ('Category', 'CategoryID')):
        raise ValueError('The native all-lists table must identify its resource category.')
    results = {}
    for row in reader:
        if not _category(row):
            continue
        name = row.get('GeneList') or (next(iter(lists)) if len(lists) == 1 else None)
        if name not in lists:
            raise ValueError('The native result contains a TF list name outside the submitted input.')
        term = _term(row)
        key = term['term_id'], name
        if key in results:
            raise ValueError('The native result repeats a TF term within the same submitted list.')
        statistics = {field: _stat(row.get(header), field) for field, header in STATISTICS.items()}
        results[key] = dict(term, list_name=name, status='reported', **statistics,
                            target_gene_ids=row.get('GeneID') or None, target_gene_symbols=row.get('Hits') or None)
    return results


def _wide(raw, lists, *, native_membership=False):
    fields, reader = _table(raw)
    members = {field.removeprefix('_MEMBER_') for field in fields if field.startswith('_MEMBER_')}
    if native_membership and not {'_PATTERN_', '_RANK_', 'GiniIndex'} <= set(fields):
        raise ValueError('Invalid native MSBio GO_membership.csv header.')
    if members != lists.keys():
        if native_membership and not members and next(reader, None) is None:
            return {}
        raise ValueError('The native TF membership columns differ from the submitted gene-list names.')
    results = {}
    for row in reader:
        if not _category(row, implied=True):
            raise ValueError('The native TF table contains a different category.')
        term = _term(row)
        for name in lists:
            key = term['term_id'], name
            if key in results:
                raise ValueError('The native TF table repeats a term ID.')
            membership = row.get('_MEMBER_' + name)
            if membership not in ('0', '1'):
                raise ValueError('Invalid native Metascape TF membership flag.')
            reported = membership == '1'
            logp = _stat(row.get('_LogP_' + name), 'log10_p') if reported else None
            if reported and logp is None:
                raise ValueError('The Metascape archive lacks the native LogP of a reported TF term.')
            # The generic columns of the multi-list QC export describe a
            # pooled/representative term, so they cannot be attributed to a list.
            result = dict(term, list_name=name, status='reported' if reported else 'not_reported',
                          log10_p=logp, membership=int(membership))
            if reported and len(lists) == 1:
                result.update({field: _stat(row.get(header), field) for field, header in STATISTICS.items()
                               if field != 'log10_p'})
                result.update(target_gene_ids=row.get('GeneID') or None, target_gene_symbols=row.get('Hits') or None)
            results[key] = result
    return results


def read_archive(path, lists, *, completed_native=False):
    try:
        with ZipFile(path) as archive:
            wide, long = (archive_table(archive, suffix) for suffix in (QC_TABLE, ALL_LISTS_TABLE))
            membership = archive_table(archive, ALL_LISTS_MEMBERSHIP) if completed_native else None
            qc_long = archive_table(archive, QC_LISTS_TABLE)
    except (BadZipFile, RuntimeError) as exc:
        raise ValueError('Upload the unmodified Metascape analysis-report ZIP archive.') from exc
    detailed = _long(qc_long, lists) if not completed_native and qc_long is not None else {}
    if not detailed and long is not None:
        detailed = _long(long, lists)
    rows = {}
    if completed_native:
        if membership is None:
            raise ValueError('Completed MSBio output is missing Enrichment_GO/GO_membership.csv.')
        rows = _wide(membership, lists, native_membership=True)
        # MSBio keeps the membership header when it omits the result tables.
        if not rows and long is None and wide is None and qc_long is None:
            return []
        reported = {key: row['log10_p'] for key, row in rows.items() if row['membership']}
        if not reported or reported != {key: row['log10_p'] for key, row in detailed.items()}:
            raise ValueError('Native MSBio membership and GO_AllLists.csv are incomplete or disagree.')
    elif wide is None and not detailed:
        raise ValueError(f'The archive supplies no verifiable {CATEGORY} category table. '
                         'A missing table does not establish that the category was analyzed.')
    if wide is not None:
        rows = _wide(wide, lists)
    for key, result in detailed.items():
        if key in rows:
            prior = rows[key]
            if prior['status'] != 'reported' or (result['log10_p'] is not None
                    and result['log10_p'] != prior['log10_p']):
                raise ValueError('Native TF tables disagree on a reported term or its LogP.')
            result = prior | {field: value for field, value in result.items() if value is not None}
        rows[key] = result
    terms = {item['term_id']: {field: item[field] for field in
                              ('term_id', 'description', 'resource', 'category', 'category_id')}
             for item in rows.values()}
    return [rows.get((term, name), dict(identity, list_name=name, status='not_reported'))
            for term, identity in terms.items() for name in lists]


def provenance(declared):
    fields = {'tool_version', 'database_version', 'source_species', 'analysis_species', 'parameters', 'background', 'job_reference'}
    if declared is not None and (not isinstance(declared, Mapping) or set(declared) - fields):
        raise ValueError('Metascape provenance accepts tool_version, database_version, source_species, '
                         'analysis_species, parameters, background and job_reference.')
    return dict(declared or {})
