"""Read-only queries against a pinned GWAS Catalog association index."""
from contextlib import closing
from functools import lru_cache
from pathlib import Path
import json
import math
import sqlite3
import zlib

from agent.orchestration.scientific_inputs import ScientificInputRequired, ScientificInputRequirement
from agent.schemas.verification_authority import digest
from agent.tools._file_identity import pins as verified_files, snapshot
from agent.tools._native_process import NativeExecutionError
from .sequence_prediction import library

KIND = 'gwas_catalog'
SCHEMA = 'gwas_catalog.v2'
SOURCE_ROLES = frozenset(('associations', 'trait_mapping', 'ontology'))


def release_counts(db):
    status = dict(db.execute('SELECT status, COUNT(*) FROM association GROUP BY status'))
    return dict(associations=sum(status.values()), association_status=status,
        mapped_traits=db.execute('SELECT COUNT(DISTINCT trait_id) FROM association_trait').fetchone()[0],
        association_trait_links=db.execute('SELECT COUNT(*) FROM association_trait').fetchone()[0],
        distinct_mapped_loci=db.execute('SELECT COUNT(*) FROM '
            '(SELECT DISTINCT contig, start FROM association WHERE contig IS NOT NULL)').fetchone()[0])


def file_pins(resource):
    return {pin['path']: pin['sha256'] for pin in (resource['index'], *resource['source_files'].values())}


def connection(path):
    db = sqlite3.connect(Path(path).as_uri() + '?mode=ro&immutable=1', uri=True)
    db.row_factory = sqlite3.Row
    return closing(db)


def qualify(resource):
    source_files = resource.get('source_files', {})
    if (resource.get('schema') != SCHEMA or not resource.get('assembly') or not resource.get('species')
            or SOURCE_ROLES != source_files.keys() or not resource.get('association_archive_sha256')
            or source_files['associations']['sha256'] != resource['association_archive_sha256']):
        raise ValueError('Catalog installation needs the declared species and exact complete association archive, trait mapping and ontology.')
    with open_index({'resource': resource}) as db:
        found = {row['key']: json.loads(row['value']) for row in db.execute('SELECT key, value FROM metadata')}
        if found != {key: value for key, value in resource.items() if key != 'index'}:
            raise ValueError('Catalog index metadata differs from its qualified original sources.')
        if db.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
            raise ValueError('Catalog index failed SQLite integrity validation.')
        counts = release_counts(db)
        if (counts != resource['counts'] or counts['associations'] != resource['expected_association_rows']
                or db.execute('PRAGMA foreign_key_check').fetchone() is not None):
            raise ValueError('Catalog index does not contain the complete processed release and its trait relationships.')
    return resource


@lru_cache(maxsize=8)
def _checked_index(path, sha, stat_identity):
    pin, = verified_files([path])
    if pin['sha256'] != sha or snapshot(path) != stat_identity:
        raise ValueError('Installed Catalog index changed.')


def open_index(entry):
    pin = entry['resource']['index']
    _checked_index(pin['path'], pin['sha256'], snapshot(pin['path']))
    return connection(pin['path'])


def entry_for(identity):
    entry = library().get(identity)
    if entry['kind'] != KIND or entry['resource'].get('schema') != SCHEMA:
        raise ValueError('Select a complete mapped GWAS Catalog index built from the official association archive.')
    return entry


def select_rows(db, query, *, offset=0, limit=20, exact=False):
    query = str(query).strip().casefold()
    pattern = '%' + query.replace('\\', '\\\\').replace('%', '\\%').replace('_', '\\_') + '%'
    condition = 'name.normalized = ?' if exact else "name.normalized LIKE ? ESCAPE '\\'"
    return [dict(row) for row in db.execute(f'''
        SELECT trait.id, trait.label, trait.uri, trait.association_count, trait.study_count, trait.locus_count
        FROM trait WHERE trait.id IN (SELECT name.trait_id FROM name WHERE {condition})
          AND (trait.association_count > 0 OR trait.id IN (SELECT parent FROM ancestry))
        ORDER BY trait.label COLLATE NOCASE, trait.id LIMIT ? OFFSET ?
    ''', (query if exact else pattern, limit, offset))]


def search(resource_id, query='', *, offset=0, limit=20):
    if len(query) > 200 or not 0 <= offset or not 1 <= limit <= 50:
        raise ValueError('Invalid trait search bounds.')
    with open_index(entry_for(resource_id)) as db:
        rows = select_rows(db, query, offset=offset, limit=limit + 1)
    return dict(items=rows[:limit], next_offset=offset + limit if len(rows) > limit else None)


def selection_shape(value):
    return (isinstance(value, list) and bool(value) and all(isinstance(item, dict) and set(item) == {'id', 'scope'}
        and type(item['id']) is str and item['scope'] in ('exact', 'descendants') for item in value)
        and len({(item['id'], item['scope']) for item in value}) == len(value))


def validate_selection(resource_id, value):
    if not selection_shape(value):
        return False
    with open_index(entry_for(resource_id)) as db:
        return all(db.execute('SELECT 1 FROM trait WHERE id=? AND (association_count>0 OR '
            'EXISTS(SELECT 1 FROM ancestry WHERE parent=?))', (item['id'], item['id'])).fetchone() for item in value)


def installed_catalogs():
    try:
        entries = library().entries()
    except NativeExecutionError as exc:
        if exc.code != 'NATIVE_EXECUTION_UNAVAILABLE':
            raise
        return ()
    return tuple(sorted((e for e in entries if e['kind'] == KIND and e['resource'].get('schema') == SCHEMA),
                        key=lambda e: (e['label'], e['version'], e['id'])))


def matching_catalogs(entries, identity):
    if not identity:
        return entries
    name = identity.strip().casefold().removeprefix('the ').removeprefix('installed ')
    if name == 'gwas catalog':
        return entries
    if name == 'nhgri-ebi gwas catalog':
        return tuple(e for e in entries if e['label'].casefold().startswith(name)
                     or any('www.ebi.ac.uk/gwas/' in url for url in e['resource'].get('urls', {}).values()))
    return tuple(e for e in entries if identity in (e['id'], e['label'], e['version']))


def bind_traits(entry, queries, default_scope='exact', cutoff=None, *, member=None):
    queries = queries or ()
    if isinstance(queries, str):
        queries = (queries,)
    resolved = []
    if queries and all(isinstance(value, dict) for value in queries):
        if not validate_selection(entry['id'], list(queries)):
            raise ValueError('One or more selected Catalog trait identities or scopes are invalid.')
        return list(queries)
    if default_scope not in ('exact', 'descendants') or any(type(query) is not str for query in queries):
        raise ValueError('Select trait IDs or names with exact or descendant scope.')
    with open_index(entry) as db:
        for query in queries:
            direct = db.execute('SELECT id FROM trait WHERE id = ? COLLATE NOCASE AND (association_count>0 '
                'OR id IN (SELECT parent FROM ancestry))', (query.strip(),)).fetchone()
            candidates = [direct] if direct is not None else select_rows(db, query, exact=True, limit=2)
            if len(candidates) != 1:
                break
            selection = dict(id=candidates[0]['id'], scope=default_scope)
            if selection not in resolved:
                resolved.append(selection)
        else:
            if resolved:
                return resolved
    operand = 'association_selections' if member else 'catalog_traits'
    raise ScientificInputRequired(ScientificInputRequirement(operand, operand, 'scalar', member=member,
        applicability={'indexed_selection': dict(resource_id=entry['id'], label=entry['label'],
            initial_query=queries[0] if queries else '', selected=resolved, default_scope=default_scope,
            association_p_max=cutoff)},
        messages=('Choose exact GWAS Catalog trait identities and ontology scope.',)))


def scope_ids(db, ontology_id, scope):
    return [ontology_id, *(row['child'] for row in db.execute(
        'SELECT child FROM ancestry WHERE parent=? ORDER BY child', (ontology_id,))) ] if scope == 'descendants' else [ontology_id]


def association_query(trait_ids, cutoff):
    sql = '''WITH selected AS (
        SELECT DISTINCT association_id FROM association_trait WHERE trait_id IN (SELECT value FROM json_each(?)))
        SELECT association.* FROM selected JOIN association ON association.id=selected.association_id'''
    args = [json.dumps(trait_ids)]
    if cutoff is not None:
        sql += ' WHERE association.pvalue <= ?'
        args.append(cutoff)
    return sql, args


def validate_cutoff(cutoff):
    if cutoff is not None and (type(cutoff) not in (int, float) or not math.isfinite(cutoff) or not 0 <= cutoff <= 1):
        raise ValueError('Association P-value filter must be between 0 and 1.')


def scoped_counts(db, identity, scope, cutoff=None):
    validate_cutoff(cutoff)
    sql, params = association_query(scope_ids(db, identity, scope), cutoff)
    return dict(db.execute("SELECT COUNT(*) association_count, COUNT(DISTINCT study) study_count, "
        "COUNT(DISTINCT contig || ':' || start) locus_count FROM (" + sql + ")", params).fetchone())


def count_selection(resource_id, identity, scope, cutoff=None):
    if scope not in ('exact', 'descendants'):
        raise ValueError('Invalid Catalog trait scope.')
    with open_index(entry_for(resource_id)) as db:
        if not db.execute('SELECT 1 FROM trait WHERE id=?', (identity,)).fetchone():
            raise ValueError('Unknown Catalog trait.')
        return scoped_counts(db, identity, scope, cutoff)


def read_catalog_traits(entry, selections, cutoff):
    from .gwas_inputs import chrom_name, scope_id

    resource = library().check(entry)
    validate_cutoff(cutoff)
    coordinate = scope_id(resource['species'], resource['assembly'])
    traits = []
    with open_index(entry) as db:
        for selection in selections:
            ontology_id, scope = selection['id'], selection['scope']
            label = db.execute('SELECT label FROM trait WHERE id=?', (ontology_id,)).fetchone()[0]
            effective = scope_ids(db, ontology_id, scope)
            sql, params = association_query(effective, cutoff)
            loci = {(chrom_name(row['contig'], coordinate), row['start'], row['start'] + 1)
                    for row in db.execute(f'SELECT DISTINCT contig, start FROM ({sql}) WHERE contig IS NOT NULL', params)}
            counts = dict(db.execute(f'SELECT status, COUNT(*) FROM ({sql}) GROUP BY status', params))
            studies = db.execute(f'SELECT COUNT(DISTINCT study) FROM ({sql})', params).fetchone()[0]
            identity = digest(['gwas-catalog-trait-v2', entry['id'], ontology_id, scope, effective, cutoff])
            traits.append(dict(id=identity, label=f'{label} [{ontology_id}]' + (' + descendants' if scope == 'descendants' else ''),
                scope=coordinate, loci=loci, ontology_id=ontology_id, ontology_scope=scope, effective_trait_ids=effective,
                source=dict(resource_id=entry['id'], version=entry['version'], archive_date=resource['archive_date'],
                    assembly=resource['assembly'], ontology_version=resource['ontology_version'],
                    locus_semantics='curated_catalog_association_sites', index=resource['index']),
                association_p_max=cutoff, processing_counts=counts, study_count=studies))

    def evidence():
        with open_index(entry) as db:
            for trait in traits:
                sql, params = association_query(trait['effective_trait_ids'], cutoff)
                for row in db.execute(sql + ' ORDER BY association.id', params):
                    yield (trait['id'], row['id'], row['status'], row['contig'], row['start'],
                           None if row['start'] is None else row['start'] + 1, row['variant_id'],
                           json.loads(zlib.decompress(row['original'])))

    return traits, evidence(), entry['files']
