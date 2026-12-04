"""Bounded views of accepted sequence profiles and native Tomtom reports."""
import csv
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import VerifiedArtifactAuthority
from agent.tools._file_identity import checked_file
from agent.tools.analysis import sequence_attribution as attribution, sequence_prediction as sequence
from agent.tools.analysis import regulatory_motifs as motifs

SECTIONS = {
    attribution.TOOL: ('attribution_profiles',),
    motifs.TOOL: ('motif_candidates', 'motif_matches'),
}
DETAIL_SECTIONS = tuple(section for sections in SECTIONS.values() for section in sections)


def accepted_publication(step):
    record = VerifiedArtifactAuthority(step.verification.artifact_authority).to_dict()
    result = _serialize(step.result)
    path = result['manifest_path']
    manifest, sha = sequence.load(path, result['manifest_sha256'])
    if (record['publication_path'] != path or record['manifest_sha256'] != sha
            or record['resources']['manifest_identity'] != manifest
            or record['resources']['result_metadata'] != result
            or sequence.publication_type(manifest['kind'])['tool'] != step.tool_name
            or any(pin not in record['files'] for pin in manifest['files'])):
        raise ValueError('Sequence detail is outside the accepted publication.')
    return manifest, sha


def payload(manifest, name):
    pin, = (row for row in manifest['files'] if Path(row['path']).name == name)
    return pin


def _table(manifest, name):
    pin = payload(manifest, name)
    if pin['size_bytes'] > 32 * 1024**2:
        raise ValueError('This native table exceeds the on-demand detail bound.')
    path = checked_file(pin['path'], pin['sha256'])
    raw = path.read_bytes()
    if len(raw) != pin['size_bytes'] or hashlib.sha256(raw).hexdigest() != pin['sha256']:
        raise ValueError('Accepted detail bytes changed.')
    return list(csv.DictReader(io.StringIO(raw.decode()), delimiter='\t')), pin


def _attribution_source(manifest):
    path = manifest['arguments'].get('attribution_manifest_path')
    sha = manifest['provenance'].get('attribution_manifest_sha256')
    if path is None:
        return None
    if not any(pin['path'] == path and pin['sha256'] == sha for pin in manifest['sources']):
        raise ValueError('The attributed sequence source is outside the accepted motif closure.')
    return motifs._parent(path, sha)


def _records(manifest):
    records, _ = attribution.published_rows(manifest)
    return {row['sequence_id']: row for row in records}


def motif_inventory(manifest, subject=None):
    rows, pin = _table(manifest, 'motif-matches.tsv')
    by_candidate = {}
    for ordinal, row in enumerate(rows, 1):
        by_candidate.setdefault(row['Query_ID'], []).append((ordinal, row))
    parent = _attribution_source(manifest)
    records = _records(parent) if parent else {}
    analyses = parent['provenance']['analyses'] if parent else ()
    selected = set()
    if parent:
        labels = {row['value']: row['label'] for row in motifs._labels(parent)}
        selected.update(attribution._selected_ids(manifest['arguments'].get('attribution_ids'), labels))
    profiles = [dict(id=item['id'], sequence_id=item['sequence_id'], group=item['group'],
                     label=attribution.profile_label(records[item['sequence_id']]))
                for item in analyses if item['id'] in selected]
    candidates = []
    for saved in manifest['provenance']['candidates']:
        if subject is not None and subject not in (saved.get('attribution_id'), saved['id']):
            continue
        record = records.get(saved.get('sequence_id'))
        data = {key: saved[key] for key in ('id', 'attribution_id', 'sequence_id', 'group', 'mode', 'rank',
                                            'peak_index', 'start', 'end', 'query', 'score') if key in saved}
        if record:
            data['genomic_overlap'] = attribution.interval(record, saved['start'], saved['end'])
        data['reported_matches'] = len(by_candidate.get(saved['id'], ()))
        candidates.append(data)
    settings = manifest['provenance']['native_settings']
    return candidates, by_candidate, records, profiles, motifs.reporting_rule(settings), pin


def motif_details(manifest, section, subject, candidate, offset, limit, field=None):
    candidates, by_id, records, profiles, rule, pin = motif_inventory(manifest, subject)
    result = dict(reporting_rule=rule, offset=offset)
    if section == 'motif_candidates':
        result.update(profiles=profiles[offset:offset+limit] if subject is None else
                      [item for item in profiles if item['id'] == subject],
                      total_profiles=len(profiles), total_records=len(candidates),
                      records=candidates[offset:offset+limit])
        return result, pin
    summaries = {row['id']: row for row in candidates}
    if candidate is not None:
        summaries = {key: row for key, row in summaries.items() if key == candidate}
    matches = sorted((ordinal, native) for key in summaries for ordinal, native in by_id.get(key, ()))
    if field is not None:
        text = field.casefold()
        matches = [(order, row) for order, row in matches
                   if any(row[key].casefold().startswith(text) for key in ('TF_name', 'Target_ID'))]
    found = []
    for ordinal, row in matches[offset:offset+limit]:
        query = summaries[row['Query_ID']]
        match = dict(order=ordinal, candidate=query['id'], tf=row['TF_name'], accession=row['Target_ID'],
                     p_value=row['p-value'], e_value=row['E-value'], q_value=row['q-value'],
                     orientation=row['Orientation'], optimal_offset=int(row['Optimal_offset']),
                     overlap=int(row['Overlap']), alignment_available=bool(row.get('alignment')))
        if row.get('aligned_start'):
            start, end = int(row['aligned_start']), int(row['aligned_end'])
            match['aligned_sequence_span'] = [start, end]
            record = records.get(query.get('sequence_id'))
            if record:
                match['aligned_genomic_overlap'] = attribution.interval(record, start, end)
                if match['aligned_genomic_overlap']:
                    match['genomic_orientation'] = '+' if row['Orientation'] == record['interval']['strand'] else '-'
        found.append(match)
    result.update(candidates=list(summaries.values())[:limit], total_records=len(matches),
                  records=found, tf_or_accession_prefix=field)
    return result, pin


def attribution_details(manifest, subject, offset, limit):
    import numpy as np

    records = _records(manifest)
    analyses = [row for row in manifest['provenance']['analyses']
                if subject is None or subject in (row['id'], row['sequence_id'])]
    pin = payload(manifest, 'attributions.npz')
    path = checked_file(pin['path'], pin['sha256'])
    profiles = []
    with np.load(path, allow_pickle=False) as saved:
        for item in analyses[offset:offset+limit]:
            row = records[item['sequence_id']]
            start, end = item['crop']
            scores, encoded, unknown, informative, padded = attribution.profile_arrays(saved, item['id'], row)
            region = slice(start, end)
            eligible = np.flatnonzero(informative[region]) + start
            legacy_unknown = item['id'] + '_informative' not in saved and bool(unknown.any())
            data = dict(id=item['id'], sequence_id=item['sequence_id'], label=attribution.profile_label(row),
                        group=item['group'], crop=item['crop'], genomic_crop=attribution.interval(row, start, end),
                        informative_bases=len(eligible), unknown_bases=int(unknown[region].sum()),
                        outside_encoding_bases=int((~encoded[region]).sum()), padding_bases=int(padded[region].sum()),
                        historical_unknown_signal=legacy_unknown)
            if len(eligible) and not legacy_unknown:
                for name, index in (('minimum', np.argmin(scores[eligible])), ('maximum', np.argmax(scores[eligible]))):
                    pos = int(eligible[index])
                    data[name] = dict(score=float(scores[pos]), sequence_position=pos, base=row['sequence'][pos],
                                      genomic_position=attribution.interval(row, pos, pos+1))
            profiles.append(data)
    checked_file(path, pin['sha256'])
    return dict(records=profiles, offset=offset, total_records=len(analyses)), pin


def evidence(step, request):
    from .dialogue_evidence import EvidenceFact, MAX_FACT_BYTES, _bytes, _Unavailable
    from .sequence_delivery import metadata_bytes
    import json

    manifest, _ = accepted_publication(step)
    if request.section == 'attribution_profiles':
        value, pin = attribution_details(manifest, request.subject, request.offset, request.limit)
    else:
        value, pin = motif_details(manifest, request.section, request.subject, request.candidate,
                                   request.offset, request.limit, request.field)
    value = json.loads(metadata_bytes(value))
    if len(_bytes(value)) > MAX_FACT_BYTES:
        raise _Unavailable('field_size_limit')
    return (EvidenceFact(request.section, 'available', value, '/records',
                         artifact_name=Path(pin['path']).name, artifact_sha256=pin['sha256']),)


def alignment_image(manifest, ordinal):
    rows, _ = _table(manifest, 'motif-matches.tsv')
    if not 1 <= ordinal <= len(rows):
        raise ValueError('Select an actual reported match.')
    name = rows[ordinal - 1].get('alignment')
    if not name or Path(name).parent != Path('native') or Path(name).suffix != '.png':
        raise ValueError('The accepted match has no native PNG alignment.')
    pin = payload(manifest, 'tomtom-report.zip')
    path = checked_file(pin['path'], pin['sha256'])
    with ZipFile(path) as archive:
        member = archive.getinfo(name)
        if member.file_size > 8 * 1024**2:
            raise ValueError('Native alignment exceeds the preview bound.')
        png = archive.read(member)
    checked_file(path, pin['sha256'])
    if not png.startswith(b'\x89PNG\r\n\x1a\n'):
        raise ValueError('Native alignment is not a PNG.')
    return png


def _reconstruct(manifest, view_id):
    """Render one saved profile or combined overview from accepted inputs."""
    from tempfile import TemporaryDirectory
    import numpy as np

    is_motif = manifest['kind'] == motifs.KIND
    recorded = next((view for view in manifest['provenance'].get('figure_views', ())
                     if view['filename'] == view_id), None)
    source = _attribution_source(manifest) if is_motif else manifest
    if source is None:
        if recorded is None and view_id != 'native-overview':
            raise ValueError('Select an exact accepted motif overview.')
        with TemporaryDirectory(prefix='agent-sequence-view-') as directory:
            return _combined_view(Path(directory), manifest, {}, None, recorded)
    records = _records(source)
    if recorded is not None:
        view_id = recorded.get('attribution_id') or recorded['sequence_id']
    choices = [item for item in source['provenance']['analyses']
               if view_id in (item['id'], item['sequence_id'])]
    if not choices or is_motif and len(choices) != 1:
        raise ValueError('Select an exact accepted attribution profile or DNA record.')
    pin = payload(source, 'attributions.npz')
    path = checked_file(pin['path'], pin['sha256'])
    with TemporaryDirectory(prefix='agent-sequence-view-') as directory, np.load(path, allow_pickle=False) as saved:
        stage = Path(directory)
        for item in choices:
            if item['id'] + '_informative' not in saved and saved[item['id'] + '_unknown'].any():
                raise ValueError('This historical profile includes unknown-token signal.')
        if is_motif:
            item, = choices
            key = item['id']
            row = records[item['sequence_id']]
            start, end = item['crop']
            scores, *masks = attribution.profile_arrays(saved, key, row)
            profiles = {key: (item, row, scores[start:end], tuple(mask[start:end] for mask in masks))}
            png = _combined_view(stage, manifest, profiles, key, recorded)
        else:
            views = attribution._figures(stage, list(records.values()), choices, saved)
            png = (stage / views[0]['filename']).read_bytes()
        checked_file(path, pin['sha256'])
        return png


def _combined_view(stage, manifest, profiles, key, recorded):
    candidates = [dict(candidate) for candidate in manifest['provenance']['candidates']
                  if candidate.get('attribution_id') == key]
    if not candidates and recorded is None and key not in {
            view.get('attribution_id') for view in manifest['provenance'].get('figure_views', ())}:
        raise ValueError('This profile did not contribute candidates to this publication.')
    rows, _ = _table(manifest, 'motif-matches.tsv')
    ids = {candidate['id'] for candidate in candidates}
    matches = []
    for ordinal, match in enumerate(rows, 1):
        if match['Query_ID'] not in ids:
            continue
        match = dict(match)
        if key:
            match.update(aligned_start=int(match['aligned_start']), aligned_end=int(match['aligned_end']))
        if match['alignment']:
            name = f'alignment-{ordinal}.png'
            (stage / name).write_bytes(alignment_image(manifest, ordinal))
            match['alignment'] = name
        matches.append(match)
        ids.remove(match['Query_ID'])
    views = motifs._views(stage, candidates, matches, profiles, manifest['provenance']['native_settings'])
    view = views[0] if recorded is None else next(view for view in views
        if view['candidate_ids'] == recorded['candidate_ids'])
    return (stage / view['filename']).read_bytes()


from threading import Lock
_RENDER_LOCK = Lock()


def image(sessions, session_id, revision_id, output_name, view_id, alignment):
    """Read the same exact revision/output used by bounded dialogue evidence."""
    from .dialogue_evidence import _accepted, _one

    state = sessions.load(session_id)
    revision = _one([row for row in state.revisions if row.revision_id == revision_id])
    output = _one([row for row in revision.outputs if row.name == output_name])
    _, step, _, _, _ = _accepted(sessions, state, revision, output)
    if step.tool_name not in SECTIONS or (view_id is None) == (alignment is None):
        raise ValueError('Select one accepted sequence figure or native motif alignment.')
    manifest, _ = accepted_publication(step)
    if alignment is not None and step.tool_name == motifs.TOOL:
        return alignment_image(manifest, alignment)
    if view_id is None:
        raise ValueError('Select an accepted attribution profile.')
    with _RENDER_LOCK:
        return _reconstruct(manifest, view_id)
