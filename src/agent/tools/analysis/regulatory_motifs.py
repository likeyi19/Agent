"""Publish native Tomtom similarity for attribution candidates or supplied motifs."""

from functools import partial
from pathlib import Path
from shutil import copyfile

from agent.orchestration.scientific_inputs import ScientificContract, ScientificInputRequired, parameter_requirements
from agent.schemas.verification_authority import digest
from agent.tools._file_identity import checked_file, pins as file_pins, file_sha256, snapshots, unchanged
from agent.tools._native_process import call
from agent.tools.data.authority_context import owned_verification

from agent.tools.analysis.figure_fonts import save_figure

from . import epizoo_sequence as publication, sequence_prediction as sequence, sequence_attribution as attribution
from . import meme_suite as meme, motif_inputs, motif_resources

TOOL = 'annotate_regulatory_motifs'
KIND = 'regulatory_motif_annotation'
CONTRACT = 'regulatory-motif-annotation.v1'
TYPE = 'regulatory_motif_annotation.v1'
PROFILE = digest(dict(contract=CONTRACT, owner='native EpiZooSeq and MEME Suite motif annotation', version=1))
FILES = ('motif-candidates.tsv', 'motif-query.meme', 'tomtom.tsv', 'motif-matches.tsv',
         'metadata.json', 'tomtom-report.zip', 'annotation-figures.zip')
OUTPUTS = (('matches', 'motif-matches.tsv'),)
FACTS = ('n_candidates', 'n_matches', 'n_matched_candidates', 'n_figures', 'motif_reference', 'limitations')
FIELDS = dict(publication.COMMON, matches_path=(str,), matches_sha256=(str,), n_candidates=(int,),
              n_matches=(int,), n_matched_candidates=(int,), n_figures=(int,),
              motif_reference=(str,), limitations=(str,))
CANDIDATE_FIELDS = ('id', 'attribution_id', 'sequence_id', 'group', 'mode', 'rank', 'peak_index',
                    'start', 'end', 'sequence', 'query', 'score', 'chrom', 'genomic_start', 'genomic_end', 'strand',
                    'genomic_sequence_start', 'genomic_sequence_end', 'padded_bases')
NATIVE_FIELDS = ('Query_ID', 'Target_ID', 'Optimal_offset', 'p-value', 'E-value', 'q-value',
                 'Overlap', 'Query_consensus', 'Target_consensus', 'Orientation')
MATCH_FIELDS = (*NATIVE_FIELDS, 'TF_name', 'alignment', 'attribution_id', 'sequence_id',
                'aligned_start', 'aligned_end', 'chrom', 'genomic_start', 'genomic_end', 'genomic_orientation',
                'genomic_sequence_start', 'genomic_sequence_end', 'padded_bases')


def scientific_contract(arguments):
    return ScientificContract(outputs={'annotation': {'measurement': 'native_tomtom_similarity'}},
        selection={'preparation_parameters': ('attribution_ids', 'motif_collection')})


def _collection(args, library):
    entries = [entry for entry in library.entries() if entry['kind'] == 'motif_collection']
    # The reference collection is a separate hypothesis from DNA and cell species.
    # Rank collections with declared matching coverage first in the shared picker.
    species = args.get('species')
    if species:
        entries.sort(key=lambda entry: not any(motif_inputs.same_species(species, taxon, entries)
            for taxon in (entry['resource'].get('applicable_taxonomy_ids') or ())))
    return motif_inputs.select_resource(args, entries, {}, 'motif_collection', 'motif_collection', entries)


def _parent(path, sha):
    manifest, _ = sequence.load(path, sha)
    if manifest['kind'] != attribution.KIND:
        raise ValueError('Select an accepted sequence attribution publication.')
    return manifest


def _labels(parent):
    labels = {row['sequence_id']: row['original_header'] for row in parent['provenance']['sequences']}
    return [dict(value=item['id'], label=f"{labels[item['sequence_id']]} · {item['group']}")
            for item in parent['provenance']['analyses']]


def prepare_operation(arguments, context):
    from agent.schemas import StepOutputRef

    args = dict(arguments)
    source = args.get('attribution_manifest_path')
    if not any(args.get(field) is not None for field in ('attribution_manifest_path', 'motif_query_path', 'motifs')):
        return context.accepted_input('attribution', args)
    if source is not None and (observed := context.existing(source)) is not None:
        parent = _parent(observed.path, observed.sha256)
        parent_species = parent['provenance']['query_species']
        if isinstance(parent_species, dict):
            parent_species = str(parent_species['taxonomy_id'])
        if parent_species:
            args.setdefault('species', parent_species)
        if args.get('attribution_scope') == 'select':
            args = attribution.choose(args, context, 'attribution_ids', _labels(parent),
                                     'Select the sequence and group attributions for motif annotation.')
    elif isinstance(source, StepOutputRef) and source.step_id in context.selected:
        producer_species = context.selected[source.step_id][1].get('species')
        if producer_species:
            args.setdefault('species', producer_species)
    if not args.get('motif_reference_path'):
        _collection(args, sequence.library())
    return args


def _pinned(args, field):
    path = Path(args[field + '_path'])
    pin, = file_pins([path])
    if pin['sha256'] != args[field + '_sha256']:
        raise ValueError('Selected motif source changed')
    return path, pin


def _query(args, stage, bin_dir):
    from Bio import SeqIO
    from epizoo.inference.seq import extract_top_motifs_for_meme
    import numpy as np

    routes = ('attribution_manifest', 'motif_query')
    path_routes = [field for field in routes if args.get(field + '_path') is not None]
    if len(path_routes) + int(args.get('motifs') is not None) != 1:
        raise ValueError('Select accepted attribution, one motif file, or inline motifs.')
    destination = stage / 'motif-query.meme'
    sources, rows, parent, profiles = [], [], None, {}
    if path_routes == ['attribution_manifest']:
        path = Path(args['attribution_manifest_path'])
        parent = _parent(path, args['attribution_manifest_sha256'])
        pin, = (pin for pin in parent['files'] if Path(pin['path']).name == 'attributions.npz')
        before = snapshots([pin['path']])
        checked_file(pin['path'], pin['sha256'])
        sources = [*file_pins([path]), pin]
        labels = {choice['value']: choice['label'] for choice in _labels(parent)}
        selected = attribution._selected_ids(args.get('attribution_ids'), labels)
        mode = args.get('mode', 'activator')
        if mode not in ('activator', 'repressor', 'both'):
            raise ValueError('Choose positive, negative, or both contribution directions.')
        modes = ('activator', 'repressor') if mode == 'both' else (mode,)
        by_id = {row['id']: row for row in parent['provenance']['analyses']}
        records, reference_pins = attribution.published_rows(parent)
        sources.extend(reference_pins)
        dna = {row['sequence_id']: row for row in records}
        with np.load(pin['path'], allow_pickle=False) as saved:
            for key in selected:
                item = by_id[key]
                record = dna[item['sequence_id']]
                start, end = item['crop']
                full_scores, *masks = attribution.profile_arrays(saved, key, record, for_extraction=True)
                scores = full_scores[start:end]
                coverage = tuple(mask[start:end] for mask in masks)
                profiles[key] = item, record, scores, coverage
                for direction in modes:
                    candidates = extract_top_motifs_for_meme(record['sequence'][start:end], scores,
                        top_k=args.get('top_k', 5), window_size=args.get('window_size', 15),
                        mode=direction, structured=True, eligible=coverage[2])
                    for row in candidates:
                        row.update(id=f'candidate-{len(rows)+1}', attribution_id=key, sequence_id=item['sequence_id'],
                                   group=item['group'], peak_index=row['peak_index'] + start,
                                   start=row['start'] + start, end=row['end'] + start)
                        row.update(genomic_fields(record, row['start'], row['end']))
                        if 'chrom' in row:
                            row['strand'] = record['interval']['strand']
                        rows.append(row)
        unchanged(before)
    elif path_routes:
        path, query_pin = _pinned(args, 'motif_query')
        sources = [query_pin]
        with path.open(encoding='utf-8') as stream:
            first = next((line.strip() for line in stream if line.strip() and not line.startswith('#')), '')
            stream.seek(0)
            if first.startswith('MEME version'):
                copyfile(path, destination)
                rows = [dict(id=name) for name in meme.matrices(destination)]
                if not rows:
                    raise ValueError('Supply a MEME file containing DNA motif matrices.')
                return sources, rows, profiles, dict(method='supplied MEME probability matrices')
            if first.startswith('>'):
                rows = [dict(id=f'candidate-{i}', query=str(record.seq).upper(),
                             source_label=record.description) for i, record in enumerate(SeqIO.parse(stream, 'fasta'), 1)]
            else:
                rows = [dict(id=f'candidate-{i}', query=line.strip().upper()) for i, line in enumerate(
                    (line for line in stream if line.strip() and not line.startswith('#')), 1)]
        if not rows:
            raise ValueError('Supply a MEME, FASTA or IUPAC motif file with one or more motifs.')
    else:
        motifs = args['motifs']
        if isinstance(motifs, str):
            motifs = motifs.replace(',', ' ').split()
        rows = [dict(id=f'candidate-{i}', query=value.strip().upper()) for i, value in enumerate(motifs, 1)]
        if not rows:
            raise ValueError('Supply one or more IUPAC motif strings.')
    if rows:
        conversion = meme.convert_iupac(bin_dir, stage, [(row['id'], row['query']) for row in rows], destination)
    else:
        destination.write_text(f'MEME version {meme.VERSION}\n\nALPHABET= ACGT\n')
        conversion = dict(status='no_applicable_candidates')
    return sources, rows, profiles, conversion


def genomic_fields(record, start, end):
    location = attribution.interval(record, start, end)
    fields = {}
    if location:
        left, right = location['sequence_overlap']
        fields.update(chrom=location['chrom'], genomic_start=location['start'], genomic_end=location['end'],
                      genomic_sequence_start=left, genomic_sequence_end=right)
    if 'nominal_interval' in record:
        fields['padded_bases'] = end - start - (right - left if location else 0)
    return fields


def _matches(stage, candidates, query, target, profiles):
    rows = []
    by_id = {row['id']: row for row in candidates}
    for row in meme.native_tsv(stage / 'tomtom.tsv'):
        candidate = by_id[row['Query_ID']]
        target_motif = target[row['Target_ID']]
        row['TF_name'] = target_motif['name']
        name = f"align_{row['Query_ID']}_0_{row['Orientation']}{row['Target_ID']}.png"
        row['alignment'] = 'native/' + name if (stage / 'native' / name).is_file() else ''
        if 'attribution_id' in candidate:
            key = candidate['attribution_id']
            item, sequence_row, _, _ = profiles[key]
            # Tomtom reports query column zero relative to target column zero.
            offset = -int(row['Optimal_offset'])
            left, right = max(0, offset), min(query[row['Query_ID']]['width'], offset + target_motif['width'])
            if right - left != int(row['Overlap']):
                raise ValueError('Tomtom overlap differs from its native offset and matrix widths.')
            start, end = candidate['start'] + left, candidate['start'] + right
            row.update(attribution_id=key, sequence_id=item['sequence_id'], aligned_start=start, aligned_end=end)
            row.update(genomic_fields(sequence_row, start, end))
            if 'chrom' in row:
                row['genomic_orientation'] = '+' if row['Orientation'] == sequence_row['interval']['strand'] else '-'
        rows.append(row)
    return rows


def reporting_rule(settings):
    return dict(metric='E-value' if settings['evalue'] else 'q-value', threshold=settings['thresh'],
                distance=settings['dist'])


def _views(stage, candidates, matches, profiles, settings):
    from matplotlib.figure import Figure
    from matplotlib.image import imread
    from matplotlib.patches import Patch

    best = {}
    for row in matches:
        best.setdefault(row['Query_ID'], row)
    views = []
    batches = []
    for key in profiles or (None,):
        subset = [row for row in candidates if row.get('attribution_id') == key]
        batches.extend((key, offset, subset[offset:offset + 8]) for offset in range(0, max(1, len(subset)), 8))
    colors = {'activator': '#267998', 'repressor': '#a25430'}
    rule = reporting_rule(settings)
    for key, offset, subset in batches:
        shown = [row for row in subset if row['id'] in best]
        no_matches = [row['id'] for row in subset if row['id'] not in best]
        rows = (len(shown) + 1) // 2
        footer = bool(no_matches) or not subset
        heights = [2.25] * bool(key) + [1.85] * rows + [.42] * footer
        fig = Figure(figsize=(10.8, max(1.8, sum(heights) + .6)), layout='constrained')
        grid = fig.add_gridspec(len(heights), 2, height_ratios=heights)
        title = 'Native Tomtom comparison'
        if key:
            item, dna, scores, coverage = profiles[key]
            title = f"{item['group']} · {attribution.profile_label(dna)}"
            profile = fig.add_subplot(grid[0, :])
            attribution.plot_profile(profile, dna, scores, coverage, item['crop'][0],
                                     'Signed attribution and candidate windows')
            attribution._limits(profile, [(scores, coverage[2])])
            lanes = []
            for candidate in sorted(subset, key=lambda row: row['peak_index']):
                match = best.get(candidate['id'])
                color = colors[candidate['mode']]
                start, end, peak = (candidate[field] for field in ('start', 'end', 'peak_index'))
                profile.axvspan(start - .5, end - .5, color=color, alpha=.17)
                separation = max(1, len(scores) / 32)
                lane = next((i for i, last in enumerate(lanes) if peak - last > separation), len(lanes))
                if lane == len(lanes):
                    lanes.append(peak)
                else:
                    lanes[lane] = peak
                profile.text(peak, .88 - .13 * lane, candidate['id'].removeprefix('candidate-'),
                    transform=profile.get_xaxis_transform(), color=color, ha='center', fontsize=9,
                    bbox=dict(facecolor='white', edgecolor='none', alpha=.9, pad=1.4))
                if match:
                    profile.axvspan(match['aligned_start'] - .5, match['aligned_end'] - .5,
                                    color=color, alpha=.8, ymin=0, ymax=.065)
            profile.legend(handles=[*([*profile.get_legend().legend_handles] if profile.get_legend() else []),
                Patch(facecolor='#267998', alpha=.18, label='Candidate window'),
                Patch(facecolor='#267998', alpha=.8, label='First match overlap')],
                loc='upper right', fontsize=8, framealpha=.94)
        for index, candidate in enumerate(shown):
            panel = fig.add_subplot(grid[index // 2 + bool(key), index % 2])
            panel.set_axis_off()
            match = best[candidate['id']]
            headline = f"{candidate['id']}  ·  {match['TF_name'] or match['Target_ID']}"
            panel.text(.03, .98, headline, transform=panel.transAxes,
                       color=colors.get(candidate.get('mode'), '#173343'), fontsize=12, va='top', weight='bold')
            stats = f"{match['Target_ID']}  ·  strand {match['Orientation']}  ·  overlap {match['Overlap']} bp"
            panel.text(.03, .83, stats + f"\np {match['p-value']}   E {match['E-value']}   q {match['q-value']}",
                       transform=panel.transAxes, fontsize=10, va='top', linespacing=1.45)
            if match['alignment']:
                logo = panel.inset_axes([.025, .005, .95, .53])
                logo.imshow(imread(stage / match['alignment']))
                logo.set_axis_off()
        if footer:
            panel = fig.add_subplot(grid[-1, :])
            panel.set_axis_off()
            label = 'No reported match · ' + ', '.join(no_matches) if subset else 'No informative candidate peaks'
            panel.text(.015, .55, label, transform=panel.transAxes, fontsize=10, color='#455c6c')
        if offset:
            title += f' · candidates {offset + 1}–{offset + len(subset)}'
        fig.suptitle(f"{title}\nTomtom reporting · {rule['metric']} ≤ {rule['threshold']:g} · native first match shown",
                     fontsize=13, weight='bold', color='#173343')
        filename = f'view-{len(views)+1}.png'
        save_figure(fig, stage / filename, dpi=235, facecolor='white')
        views.append(dict(filename=filename, title=title, attribution_id=key,
                          sequence_id=item['sequence_id'] if key else None,
                          group=item['group'] if key else None, candidate_ids=[row['id'] for row in subset]))
    meme.archive(stage / 'annotation-figures.zip', stage, [stage / view['filename'] for view in views])
    return views

def _annotate(args, stage):
    bin_dir = meme.runtime()
    version = meme.versions(bin_dir, stage, ('tomtom',))
    sources, candidates, profiles, conversion = _query(args, stage, bin_dir)
    if args.get('motif_reference_path'):
        if args.get('motif_collection'):
            raise ValueError('Select either an installed motif collection or a supplied MEME reference.')
        path, reference_pin = _pinned(args, 'motif_reference')
        sources.append(reference_pin)
        copyfile(path, stage / 'known.meme')
        reference = dict(label='Supplied DNA motif collection', sha256=args['motif_reference_sha256'])
    else:
        library = sequence.library()
        entry = _collection(dict(args), library)
        sources.extend(entry['files'])
        reference = dict(label=entry['label'], resource_id=entry['id'], version=entry['version'],
                         conversion=motif_resources.prepare(library, entry, bin_dir, stage))
    target = meme.matrices(stage / 'known.meme')
    query = meme.matrices(stage / 'motif-query.meme')
    if not target:
        raise ValueError('The target collection contains no native DNA motif matrices.')
    flags = {'png': True, 'no-ssc': True}
    flags.update(args.get('tomtom_options', {}))
    settings = dict({key: default for key, (_, default) in meme.TOMTOM.items()}, **flags)
    settings['background'] = 'query motif file background'
    matches = []
    if candidates:
        if any('/' in key or '\\' in key or any(ord(char) < 32 for char in key)
               for key in (*query, *target)):
            raise ValueError('Native motif identifiers must be safe as report filenames.')
        receipt = meme.invoke(bin_dir, 'tomtom', stage, dict(query='motif-query.meme', target='known.meme'), flags)
        if receipt['return_code']:
            raise ValueError(f"Native Tomtom exited with status {receipt['return_code']}.")
        copyfile(stage / 'native' / 'tomtom.tsv', stage / 'tomtom.tsv')
        matches = _matches(stage, candidates, query, target, profiles)
    else:
        receipt = dict(status='no_applicable_candidates')
        publication.table(stage / 'tomtom.tsv', NATIVE_FIELDS, ())
    publication.table(stage / 'motif-candidates.tsv', CANDIDATE_FIELDS,
        (tuple(row.get(key, '') for key in CANDIDATE_FIELDS) for row in candidates))
    publication.table(stage / 'motif-matches.tsv', MATCH_FIELDS,
        (tuple(row.get(key, '') for key in MATCH_FIELDS) for row in matches))
    archive_files = [*stage.glob('native/*'), stage / 'motif-query.meme', stage / 'known.meme',
                     *stage.glob('*.log'), *stage.glob('*-execution.json')]
    meme.archive(stage / 'tomtom-report.zip', stage, sorted(path for path in archive_files if path.is_file()))
    provenance = dict(method='MEME Suite Tomtom', version=version, reference=reference,
        query_conversion=conversion, native_settings=settings, native_execution=receipt,
        reference_sha256=file_sha256(stage / 'known.meme'),
        extraction=dict(method='epizoo.inference.seq.extract_top_motifs_for_meme',
                        mode=args.get('mode', 'activator'), top_k=args.get('top_k', 5),
                        window_size=args.get('window_size', 15)) if profiles else None,
        attribution_manifest_sha256=args.get('attribution_manifest_sha256'), candidates=candidates,
        display='Candidate windows are shaded. Bottom bars show aligned query segments for the first reported match.')
    views = _views(stage, candidates, matches, profiles, settings)
    provenance['figure_views'] = views
    sequence.write(stage / 'metadata.json', provenance)
    return dict(n_candidates=len(candidates), n_matches=len(matches), n_figures=len(views),
                n_matched_candidates=len({row['Query_ID'] for row in matches}), motif_reference=reference['label'],
                limitations=f"Tomtom reported motif similarity at {reporting_rule(settings)['metric']} ≤ {settings['thresh']:g}. "
                            'Each row retains its own statistical support. TF binding and regulatory activity require experimental evidence.'), sources, provenance


def execute(values, execution_identity=None):
    args = sequence.arguments(values)
    return call('regulatory_motifs', dict(values=args, execution_identity=execution_identity),
                lambda: publication._output(args, execution_identity, KIND, partial(_annotate, args)))


def annotate_regulatory_motifs(output_dir, attribution_manifest_path=None, attribution_manifest_sha256=None,
        attribution_ids=None, attribution_scope=None, motif_query_path=None, motif_query_sha256=None, motifs=None,
        motif_reference_path=None, motif_reference_sha256=None, motif_collection=None, species=None,
        top_k=None, window_size=None, mode=None, tomtom_options=None):
    return execute({key: value for key, value in locals().items() if value is not None})


@owned_verification(KIND)
def verify(path, *, expected_sha256):
    return sequence._verify(path, expected_sha256, KIND)
