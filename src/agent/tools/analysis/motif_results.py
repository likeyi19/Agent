"""Project MEME Suite reports without recalculating scientific statistics."""
from pathlib import Path

from .meme_suite import html_data, matrices, native_tsv

DISCOVERY = {'MEME': 'meme_out/meme.txt', 'STREME': 'streme_out/streme.txt'}
SEA_COLUMNS = {
    'RANK': 'sea_rank', 'CONSENSUS': 'consensus', 'TP': 'primary_matches', 'TP%': 'primary_match_percent',
    'FP': 'control_matches', 'FP%': 'control_match_percent', 'ENR_RATIO': 'enrichment_ratio',
    'SCORE_THR': 'score_threshold', 'PVALUE': 'p_value', 'LOG_PVALUE': 'log_p_value',
    'EVALUE': 'e_value', 'LOG_EVALUE': 'log_e_value', 'QVALUE': 'q_value', 'LOG_QVALUE': 'log_q_value',
}
STATS = (*SEA_COLUMNS.values(), 'primary_denominator', 'control_denominator')
IDENTITY = ('group', 'population_id', 'species', 'source', 'motif_id', 'accession', 'name', 'width', 'matrix_file')
TERM_FIELDS = (*IDENTITY, *STATS, 'sea_family', 'native_cluster', 'representative', 'xstreme_rank', 'motif_identity',
               'discovery_statistic', 'discovery_e_value', 'discovery_e_value_accurate', 'discovery_sites',
               'annotation_source', 'annotation_motif', 'annotation_matches', 'native_logo')
PANEL_FIELDS = (*IDENTITY, *STATS, 'evaluated')
TOMTOM_FIELDS = ('query_group', 'target_group', 'query_population_id', 'target_population_id', 'query_source', 'target_source', 'query_matrix', 'target_matrix',
                 'Query_ID', 'Target_ID', 'Optimal_offset', 'p-value', 'E-value', 'q-value', 'Overlap',
                 'Query_consensus', 'Target_consensus', 'Orientation', 'q_threshold', 'alignment',
                 'query_motif_identity', 'target_motif_identity')


def source_name(database):
    name = Path(database).name
    return 'MEME' if name in ('meme.xml', 'meme.txt') else 'STREME' if name in ('streme.xml', 'streme.txt') else 'known'


def sea(path):
    report = html_data(path / 'sea.html')
    positive = report['sequence_db']
    negative = report.get('control_db', {})
    primary_n = positive['count'] - positive.get('holdout', 0)
    control_n = negative['count'] - negative.get('holdout', 0) if 'count' in negative else None
    for row in native_tsv(path / 'sea.tsv'):
        source = source_name(row['DB'])
        yield source, motif_identity(source, row['ID'], row.get('ALT_ID')), dict(
            {field: row.get(column) for column, field in SEA_COLUMNS.items()},
            primary_denominator=primary_n, control_denominator=control_n)


def motif_identity(source, native_id, alternate_id):
    return alternate_id if source == 'MEME' and alternate_id else native_id


def enrich(group, root, directory, known, report, diagnostics):
    native = directory / 'xstreme'
    reported = {}
    if (native / 'xstreme.tsv').is_file():
        try:
            for row in native_tsv(native / 'xstreme.tsv'):
                source = row['SOURCE'] if row['SOURCE'] in DISCOVERY else 'known'
                reported[source, motif_identity(source, row['ID'], row.get('ALT_ID'))] = row
        except (OSError, ValueError, KeyError, TypeError) as exc:
            diagnostics.append('XSTREME ranked table unavailable: ' + type(exc).__name__)
            reported.clear()
    discovered = {}
    for name, path in DISCOVERY.items():
        if (native / path).is_file():
            try:
                discovered[name] = matrices(native / path, alternate_identity=name == 'MEME')
            except (OSError, ValueError, KeyError, StopIteration) as exc:
                diagnostics.append(name + ' matrix unavailable: ' + type(exc).__name__)
    all_matrices = dict(discovered, known=known)
    facts = {}
    successful = {job['name'] for job in report.get('programs', ()) if job['status'] == 0 and not job['oot']}
    for label, family, job in (('sea_disc_out', 'discovered_only', 'sea_disc'), ('sea_out', 'xstreme_joint', 'sea')):
        path = native / label
        if job in successful and (path / 'sea.tsv').is_file():
            try:
                observed = {(source, identifier): dict(row, sea_family=family)
                            for source, identifier, row in sea(path)}
                facts.update(observed)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                diagnostics.append(job + ' statistics unavailable: ' + type(exc).__name__)
    info = {}
    for item in report.get('motifs', ()):
        program = item['pgm'].upper()
        source = program if program in DISCOVERY else 'known'
        info[source, motif_identity(source, item['id'], item.get('alt'))] = item
    terms = []
    for source, collection in all_matrices.items():
        for identifier, matrix in collection.items():
            identity = (source, identifier)
            if source == 'known' and identity not in facts and identity not in info:
                continue
            item = info.get(identity, {})
            row = reported.get(identity, {})
            matrix_file = 'known.meme' if source == 'known' else str((native / DISCOVERY[source]).relative_to(root))
            logo = native / (f"logo{item['idx']}.png" if item.get('idx') else '')
            terms.append(dict(**population_fields(group), source=source, motif_id=matrix['id'],
                motif_identity=identifier, accession=identifier if source == 'known' else '', name=item.get('alt') or matrix['name'],
                width=matrix['width'], matrix_file=matrix_file,
                discovery_statistic=matrix.get('matrix_score') if source != 'known' else None,
                discovery_e_value=matrix.get('matrix_e_value') if source != 'known' else None,
                discovery_e_value_accurate=item.get('pgm_evalue_accurate') if source != 'known' else None,
                discovery_sites=matrix.get('matrix_sites') if source != 'known' else None,
                native_cluster=row.get('CLUSTER'), representative=row.get('SEED_MOTIF'),
                xstreme_rank=row.get('RANK'), annotation_source=row.get('SIM_SOURCE'),
                annotation_motif=row.get('SIM_MOTIF'), annotation_matches=item.get('tomtom_matches'),
                native_logo=str(logo.relative_to(root)) if logo.is_file() else None,
                **facts.get(identity, {})))
    return terms, discovered


def population_fields(group):
    return dict(group=group['name'], population_id=group['population_id'], species=', '.join(group['species']))


def comparison(group, known, directory):
    fields = population_fields(group)
    by_id = {identifier: row for source, identifier, row in sea(directory) if source == 'known'}
    if by_id.keys() - known.keys():
        raise ValueError('Native common-panel output contains unknown motif accessions.')
    return [dict(**fields, source='known', motif_id=identifier, accession=identifier,
                 name=matrix['name'], width=matrix['width'], matrix_file='known.meme',
                 evaluated=identifier in by_id, **by_id.get(identifier, {})) for identifier, matrix in known.items()]


def tomtom(query, target, query_source, target_source, directory, root, q, query_ids, target_ids):
    for row in native_tsv(directory / 'tomtom.tsv'):
        # Tomtom writes --png alignments for reported matches when available.
        suffix = '+' if row['Orientation'] == '+' else '-'
        alignment_name = f"align_{row['Query_ID']}_0_{suffix}{row['Target_ID']}.png"
        alignment = directory / alignment_name
        yield dict(row, query_group=query['name'], target_group=target['name'],
            query_population_id=query['population_id'], target_population_id=target['population_id'], query_source=query_source[1],
            target_source=target_source[1],
            query_matrix=str((root / query_source[0] / 'xstreme' / DISCOVERY[query_source[1]]).relative_to(root)),
            target_matrix=str((root / target_source[0] / 'xstreme' / DISCOVERY[target_source[1]]).relative_to(root)),
            query_motif_identity=query_ids[row['Query_ID']], target_motif_identity=target_ids[row['Target_ID']],
            q_threshold=q, alignment=str(alignment.relative_to(root)) if alignment.is_file() else '')
