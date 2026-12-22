"""Prepare and publish EpiZoo's native signed sequence attributions."""

from dataclasses import replace
from functools import partial
from inspect import getfile
import hashlib
from pathlib import Path

from agent.orchestration.scientific_inputs import (
    ScientificContract, ScientificInputRequired, parameter_requirements,
)
from agent.tools._cancellation import cancellation_checkpoint
from agent.schemas.verification_authority import digest
from agent.tools._file_identity import pins as file_pins, snapshots, unchanged
from agent.tools._native_process import call
from agent.tools.data.authority_context import owned_verification
from agent.tools.models import epizoo_sequence as model_bundle

from agent.tools.analysis.figure_fonts import save_figure

from . import epizoo_sequence as model_owner, sequence_prediction as sequence

TOOL = 'interpret_regulatory_sequences'
KIND = 'regulatory_sequence_attribution'
CONTRACT = 'regulatory-sequence-attribution.v1'
TYPE = 'regulatory_sequence_attribution.v1'
PROFILE = digest(dict(contract=CONTRACT, owner='native EpiZooSeq attribution', version=1))
FILES = ('sequences.fasta', 'attributions.npz', 'attributions.tsv', 'metadata.json', 'attribution-figures.zip')
OUTPUTS = (('scores', 'attributions.tsv'),)
FACTS = ('n_sequences', 'n_combinations', 'groups', 'n_figures', 'measurement', 'limitations')
FIELDS = dict(model_owner.COMMON, scores_path=(str,), scores_sha256=(str,), n_sequences=(int,),
              n_combinations=(int,), groups=(list,), n_figures=(int,), measurement=(str,), limitations=(str,))


def scientific_contract(arguments):
    return ScientificContract(outputs={'attribution': {'measurement': 'signed_integrated_gradients'}},
        selection={'preparation_parameters': ('sequence_model_resource', 'sequence_ids', 'track_windows',
                                               'groups', 'pair_choices')})


def choose(arguments, context, field, choices, message):
    """Project actual record labels into the existing multiple-selection form."""
    selected = arguments.get(field)
    if selected == 'all':
        return arguments
    if selected is not None:
        return arguments
    if len(choices) <= 1:
        return arguments
    requirement, = parameter_requirements(context.tool, (field,))
    raise ScientificInputRequired(replace(requirement,
        applicability={**requirement.applicability, 'multiple_selection': choices, 'select_all': False},
        messages=(message,)), bindings=arguments)


def _sequence_labels(path, *, accepted=False):
    from Bio import SeqIO

    with open(path, encoding='utf-8') as stream:
        first = next((line for line in stream if line.strip()), '')
        stream.seek(0)
        if first.startswith('>'):
            return [dict(value=record.id if accepted else f'sequence-{i}', label=record.description)
                    for i, record in enumerate(SeqIO.parse(stream, 'fasta'), 1)]
        return [dict(value=f'sequence-{i}', label=row[3] if len(row) >= 4 else f'{row[0]}:{row[1]}-{row[2]}',
                     detail=f'{row[0]}:{row[1]}-{row[2]}' + (f' ({row[5]})' if len(row) > 5 else ''))
                for i, row in enumerate((line.rstrip().split('\t') for line in stream
                                         if line.strip() and not line.startswith('#')), 1) if len(row) >= 3]


def _track_labels(manifest):
    if manifest['kind'] != model_owner.TRACK_KIND:
        raise ValueError('Select the discrete DNA output for a discrete prediction.')
    pin, = (pin for pin in manifest['files'] if Path(pin['path']).name == 'sequence-records.json')
    rows = sequence.read(pin['path'], pin['sha256'])
    return [dict(value=f"{row['ordinal']}{strand}", label=f"{row['original_header']} ({strand})")
            for row in rows for strand in ('+', '-')]


def _pair_offers(records, groups):
    return [dict(value=f"{row['value']}:{index}", label=f"{row['label']} · {group}",
                 sequence=row['value'], group=group)
            for row in records for index, group in enumerate(groups)]


def prepare_operation(arguments, context):
    from agent.schemas import StepOutputRef

    track = arguments.get('track_manifest_path')
    labels = []
    paired = arguments.get('pair_mode') == 'independent'
    if track is not None:
        observed = context.existing(track)
        if observed is not None:
            manifest, _ = sequence.load(observed.path, observed.sha256)
            windows = _track_labels(manifest)
            arguments = choose(arguments, context, 'track_windows', windows,
                               'Select the genomic windows and orientations to interpret.')
            selected = _selected_ids(arguments.get('track_windows'), {row['value']: row['label'] for row in windows})
            labels = [dict(row, value='window-' + row['value']) for row in windows if row['value'] in selected]
        elif not arguments.get('track_windows'):
            raise ScientificInputRequired(*parameter_requirements(context.tool, ('track_windows',)), bindings=arguments)
    else:
        arguments = model_owner.prepare_prediction(arguments, context)
        if arguments.get('region') or arguments.get('sequence'):
            labels = [dict(value='sequence-1', label=arguments.get('region') or 'inline sequence')]
        else:
            path = arguments.get('sequence_path')
            arguments = context.coordinate_arguments(arguments, path)
            observed = context.existing(path)
            if observed is not None and not arguments.get('pairs'):
                before = observed.checked_snapshot()
                labels = _sequence_labels(observed.path, accepted=observed.accepted_binding is not None)
                unchanged(before)
                if not paired:
                    arguments = choose(arguments, context, 'sequence_ids', labels, 'Select DNA records for attribution.')

    source = arguments.get('sequence_model_path')
    selected = arguments.get('sequence_model_resource')
    if source is None and selected is None and not arguments.get('weights_path'):
        # Track DNA is already materialized, so model selection needs no DNA
        # preparation on this branch.
        from agent.tools._native_process import NativeExecutionError
        try:
            labels = tuple(entry['label'] for entry in sequence.library().entries()
                           if entry['kind'] == 'sequence_predictor' and entry['resource']['family'] == 'EpiZooSeq')
        except NativeExecutionError:
            labels = ()
        if labels:
            requirement, = parameter_requirements(context.tool, ('sequence_model_resource',))
            raise ScientificInputRequired(replace(requirement, choices=labels), bindings=arguments)
        return context.accepted_input('sequence_model', arguments)
    if arguments.get('groups') is not None or arguments.get('pairs') is not None or arguments.get('pair_choices'):
        return arguments
    if arguments.get('weights_path'):
        groups = model_owner.external_metadata(arguments,context)['groups']
    elif selected:
        entries = [entry for entry in sequence.library().entries()
                   if entry['kind'] == 'sequence_predictor' and entry['resource']['family'] == 'EpiZooSeq'
                   and selected in (entry['id'], entry['label'])]
        if len(entries) != 1:
            raise ValueError('Select an exact installed EpiZooSeq model.')
        groups = model_bundle.bundle_metadata(entries[0]['resource']['bundle']['path'])['groups']
    elif (observed := context.existing(source)) is not None:
        groups = sequence.load(observed.path, observed.sha256)[0]['result']['groups']
    elif isinstance(source, StepOutputRef):
        groups = ()
    else:
        groups = ()
    if paired and labels and groups:
        requirement, = parameter_requirements(context.tool, ('pair_choices',))
        raise ScientificInputRequired(replace(requirement, applicability={'selection_builder': dict(
            items=_pair_offers(labels, groups), fields=[dict(key='sequence', label='DNA record',
                labels={row['value']: row['label'] for row in labels}),
                                                      dict(key='group', label='Model cell group')])},
            messages=('Add the specific DNA record and cell group combinations to analyze.',)), bindings=arguments)
    return choose(arguments, context, 'groups', [dict(value=group, label=group) for group in groups],
                  'Select the model cell groups to analyze for each selected DNA record.')


def track_records(args):
    import numpy as np

    path, sha = args['track_manifest_path'], args['track_manifest_sha256']
    manifest, _ = sequence.load(path, sha)
    choices = _track_labels(manifest)
    selected = args.get('track_windows')
    if selected == 'all':
        selected = [choice['value'] for choice in choices]
    if not selected:
        raise ValueError('Select at least one actual track window and its DNA orientation.')
    available = {choice['value']: choice['label'] for choice in choices}
    windows = _selected_ids(selected, available)
    pin, = (pin for pin in manifest['files'] if Path(pin['path']).name == 'window-orientations.npz')
    from agent.tools._file_identity import checked_file
    before = snapshots([pin['path']])
    checked_file(pin['path'], pin['sha256'])
    reference = manifest['provenance']['reference']
    chrom = manifest['arguments']['region'].split(':')[0]
    index_pin, = (pin for pin in manifest['sources'] if Path(pin['path']).suffix == '.fai')
    contigs = reference_contigs(index_pin)
    rows = []
    with np.load(pin['path'], allow_pickle=False) as saved:
        for key in windows:
            index, strand = int(key[:-1]) - 1, key[-1]
            start, end = int(saved['starts'][index]), int(saved['ends'][index])
            dna = str(saved['forward_sequences' if strand == '+' else 'reverse_sequences'][index])
            rows.append(dict(sequence_id=f'window-{key}', original_header=available[key], sequence=dna,
                original_sequence=dna, sequence_sha256=hashlib.sha256(dna.encode('ascii')).hexdigest(),
                center=int(saved['centers'][index]),
                **track_coordinates(chrom, contigs[chrom], start, end, strand, dna)))
    unchanged(before)
    return rows, [*file_pins([path]), pin, index_pin], reference


def reference_contigs(fai):
    from agent.tools._file_identity import checked_file

    before = snapshots([fai['path']])
    index_path = checked_file(fai['path'], fai['sha256'])
    with index_path.open(encoding='utf-8') as stream:
        contigs = {name: int(length) for name, length, *_ in (line.split('\t') for line in stream)}
    unchanged(before)
    return contigs


def published_rows(manifest):
    """Recover the physical mapping for a legacy accepted track attribution."""
    rows = manifest['provenance']['sequences']
    if 'track_manifest_path' not in manifest['arguments'] or all('nominal_interval' in row for row in rows):
        return rows, ()
    path = manifest['arguments']['track_manifest_path']
    sha = manifest['arguments']['track_manifest_sha256']
    if not any(pin['path'] == path and pin['sha256'] == sha for pin in manifest['sources']):
        raise ValueError('The track is outside the accepted attribution closure.')
    track, _ = sequence.load(path, sha)
    pin, = (pin for pin in track['sources'] if Path(pin['path']).suffix == '.fai')
    contigs = reference_contigs(pin)
    def corrected(row):
        if 'nominal_interval' in row:
            return row
        value = row['interval']
        chrom = value['chrom']
        return dict(row, **track_coordinates(chrom, contigs[chrom], value['start'], value['end'],
                                             value['strand'], row['sequence']))
    return [corrected(row) for row in rows], (pin,)


def track_coordinates(chrom, contig_length, start, end, strand, dna):
    """Project the accepted nominal window onto actual reference bases."""
    left, right = max(0, start), min(contig_length, end)
    leading, trailing = left - start, end - right
    if strand == '-':
        leading, trailing = trailing, leading
    if (not left < right or len(dna) != end - start
            or dna[:leading] != 'N' * leading or dna[len(dna)-trailing:] != 'N' * trailing):
        raise ValueError('The accepted oriented window does not match its reference padding.')
    physical = dict(chrom=chrom, start=left, end=right, strand=strand, coordinates='0-based half-open')
    return dict(interval=physical, nominal_interval=dict(physical, start=start, end=end),
                genomic_sequence_span=[leading, len(dna) - trailing], contig_length=contig_length)


def records(args):
    routes = sum(args.get(field) is not None for field in ('sequence', 'sequence_path', 'region', 'track_manifest_path'))
    if routes != 1:
        raise ValueError('Select one DNA source, genomic interval or set of accepted oriented track windows.')
    if args.get('track_manifest_path'):
        return track_records(args)
    if args.get('region'):
        import pysam
        from epizoo.data.ccre import parse_region
        from .sequence_reference import resolve_genome, extract

        chrom, start, end = parse_region(args['region'])
        strand = args.get('strand', '+')
        ref, entry = resolve_genome(args.get('assembly'), args.get('species'), args.get('genome_resource'))
        genome = ref['genome']
        with pysam.FastaFile(genome['fasta']['path'], filepath_index=genome['fai']['path']) as fasta:
            if chrom not in fasta.references or not 0 <= start < end <= fasta.get_reference_length(chrom):
                raise ValueError('Select an in-bounds genomic interval.')
            dna = extract(fasta, chrom, start, end, strand)
        return [dict(sequence_id='sequence-1', original_header=args['region'], sequence=dna, original_sequence=dna,
                     sequence_sha256=hashlib.sha256(dna.encode('ascii')).hexdigest(),
                     interval=dict(chrom=chrom, start=start, end=end, strand=strand, coordinates='0-based half-open'))], entry['files'], ref
    return sequence.records(args, epizoo=True)


def _selected_ids(value, choices, *, default_all=True):
    if value is None and default_all or value == 'all':
        return tuple(choices)
    values = (value,) if isinstance(value, str) and value in choices else (
        tuple(part.strip() for part in value.split(',')) if isinstance(value, str) else tuple(value or ()))
    resolved = []
    for item in values:
        if item in choices:
            resolved.append(item)
        else:
            aliases = [key for key, label in choices.items() if label == item]
            if len(aliases) != 1:
                raise ValueError(f'Select an exact available label: {item!r}.')
            resolved.extend(aliases)
    if not resolved or len(resolved) != len(set(resolved)):
        raise ValueError('Select a nonempty set of distinct available labels.')
    return tuple(resolved)


def combinations(args, rows, groups):
    labels = {row['sequence_id']: row['original_header'] for row in rows}
    group_labels = {group: group for group in groups}
    pairs = args.get('pairs')
    if isinstance(pairs, dict):
        if set(pairs) == {'pairs'}:
            pairs = pairs['pairs']
        else:
            indices = sorted({int(key.split('_')[1]) for key in pairs})
            if set(pairs) != {f'{field}_{index}' for index in indices for field in ('sequence', 'group')}:
                raise ValueError('Supply one exact DNA record and one group for each pairing.')
            pairs = [dict(sequence=pairs[f'sequence_{index}'], group=pairs[f'group_{index}'])
                     for index in indices]
    choices = args.get('pair_choices')
    if choices:
        encoded = {f'{key}:{index}': (key, group) for key in labels for index, group in enumerate(groups)}
        if pairs is not None or any(choice not in encoded for choice in choices):
            raise ValueError('Select exact available sequence and group combinations.')
        pairs = [dict(sequence=encoded[choice][0], group=encoded[choice][1]) for choice in choices]
    elif pairs is None and args.get('pair_mode') == 'independent':
        raise ValueError('Select the independent sequence and cell group combinations.')
    if pairs is not None:
        if not pairs or args.get('sequence_ids') is not None or args.get('groups') is not None:
            raise ValueError('Use explicit pairs or separate sequence and group selections.')
        resolved = []
        for pair in pairs:
            if not isinstance(pair, dict) or set(pair) != {'sequence', 'group'}:
                raise ValueError('Each pair needs one sequence label and one group label.')
            keys = _selected_ids(pair['sequence'], labels, default_all=False)
            names = _selected_ids(pair['group'], group_labels, default_all=False)
            if len(keys) != 1 or len(names) != 1:
                raise ValueError('Each pairing must select exactly one sequence and group.')
            resolved.append((keys[0], names[0]))
        if len(resolved) != len(set(resolved)):
            raise ValueError('Select distinct sequence and group pairs.')
        return tuple(resolved)
    keys = _selected_ids(args.get('sequence_ids'), labels)
    names = _selected_ids(args.get('groups'), group_labels)
    return tuple((key, name) for key in keys for name in names)


def interval(row, start, end):
    """Return the physical overlap of a half-open slice on the oriented DNA."""
    parent = row.get('interval')
    if parent is None:
        return None
    first, last = row.get('genomic_sequence_span', (0, parent['end'] - parent['start']))
    start, end = max(start, first), min(end, last)
    if start >= end:
        return None
    if parent['strand'] == '-':
        left, right = parent['end'] - (end-first), parent['end'] - (start-first)
    else:
        left, right = parent['start'] + start-first, parent['start'] + end-first
    return dict(parent, start=left, end=right, sequence_overlap=[start, end])


def padding_mask(row):
    import numpy as np

    length = len(row['sequence'])
    first, last = row.get('genomic_sequence_span', (0, length))
    positions = np.arange(length)
    return (positions < first) | (positions >= last)


def profile_arrays(saved, key, row, *, for_extraction=False):
    """Read coverage from a current result or a compatible historical one."""
    scores, encoded, unknown = (saved[key + '_' + name] for name in ('scores', 'represented', 'unknown'))
    mask = key + '_informative'
    if for_extraction and mask not in saved and unknown.any():
        raise ValueError('This historical attribution includes unknown-token signal. Recompute the affected profile before motif extraction.')
    informative = saved[mask] if mask in saved else encoded & ~unknown
    padded = padding_mask(row)
    return scores, encoded, unknown, informative & ~padded, padded


def _crop(value, length):
    if value is None:
        return (0, length)
    if isinstance(value, dict):
        value = (value.get('start'), value.get('end'))
    if len(value) != 2 or any(type(item) is not int for item in value) or not 0 <= value[0] < value[1] <= length:
        raise ValueError('Crop must be a nonempty zero-based half-open interval within the full DNA.')
    return tuple(value)


def _plot_labels(ax, row, start):
    from matplotlib.ticker import FuncFormatter

    genomic = row.get('interval')
    if genomic is None:
        ax.set_xlabel('Sequence position (0-based)')
        return
    def coordinate(index, _):
        location = interval(row, int(index), int(index) + 1)
        return '' if location is None else f"{location['start']:,}"

    ax.xaxis.set_major_formatter(FuncFormatter(coordinate))
    ax.set_xlabel(f"{genomic['chrom']} position (0-based, {genomic['strand']} strand)")


def profile_label(row):
    label = row['original_header']
    location = row.get('interval')
    if location:
        coord = f"{location['chrom']}:{location['start']:,}–{location['end']:,}"
        if label.replace(',', '') == coord.replace(',', '').replace('–', '-'):
            return f"{coord} ({location['strand']})"
        return f"{label} · {coord} ({location['strand']})"
    return label


def plot_profile(ax, row, scores, coverage, start, title):
    import numpy as np
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator
    from epizoo.visualization import plot_attribution_logo

    encoded, unknown, informative, padded = coverage
    stop = start + len(scores)
    plot_attribution_logo(row['sequence'][start:stop], np.where(informative, scores, 0.0),
                          start_pos=start, ax=ax)
    ax.set_title(title, loc='left', fontsize=13, color='#173343', weight='bold', pad=9)
    legend = []
    for mask, label, color, hatch in (
        (unknown & ~padded, 'Unknown token', '#fae6bb', '//'),
        (~encoded & ~padded, 'Outside encoding', '#dfe8ee', None),
        (padded, 'Reference padding', '#e5deee', 'xx'),
    ):
        if mask.any():
            legend.append(Patch(facecolor=color, edgecolor='#8b91a3', hatch=hatch, label=label))
        spans = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        for left, right in spans.reshape(-1, 2):
            ax.axvspan(start + left - .5, start + right - .5, facecolor=color,
                       edgecolor='#8b91a3', hatch=hatch, linewidth=.2)
    if legend:
        ax.legend(handles=legend, loc='upper right', fontsize=8, framealpha=.92)
    ax.axhline(0, color='#526575', lw=.65, zorder=1)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.tick_params(labelsize=10)
    ax.set_ylabel('Signed contribution', fontsize=10)
    _plot_labels(ax, row, start)


def _limits(ax, profiles):
    import numpy as np

    lower = min(float(np.min(scores[mask], initial=0.0)) for scores, mask in profiles)
    upper = max(float(np.max(scores[mask], initial=0.0)) for scores, mask in profiles)
    padding = (upper - lower) * .1 or 1e-6
    ax.set_ylim(lower - padding, upper + padding)


def _figures(stage, rows, analyses, arrays):
    from matplotlib.figure import Figure
    from .meme_suite import archive

    views = []
    for row in rows:
        relevant = [item for item in analyses if item['sequence_id'] == row['sequence_id']]
        if not relevant:
            continue
        batches = [relevant] + [[item] for item in relevant] if len(relevant) > 1 else [relevant]
        for batch in batches:
            start, end = batch[0]['crop']
            comparison = len(batch) > 1
            title = f"{'Aligned attribution' if comparison else batch[0]['group']} · {profile_label(row)}"
            fig = Figure(figsize=(10, 2.8 * len(batch) + .55), layout='constrained')
            axes = fig.subplots(len(batch), 1, sharex=True, sharey=True, squeeze=False)
            limits = []
            for ax, item in zip(axes[:, 0], batch):
                scores, *coverage = profile_arrays(arrays, item['id'], row)
                scores = scores[start:end]
                coverage = tuple(mask[start:end] for mask in coverage)
                plot_profile(ax, row, scores, coverage, start, item['group'] if comparison else 'Signed nucleotide attribution')
                limits.append((scores, coverage[2]))
                if ax is not axes[-1, 0]:
                    ax.set_xlabel('')
            _limits(axes[0, 0], limits)
            fig.suptitle(title, fontsize=15, weight='bold', color='#173343')
            filename = f'view-{len(views) + 1}.png'
            save_figure(fig, stage / filename, dpi=235, facecolor='white')
            views.append(dict(filename=filename, title=title, sequence_id=row['sequence_id'],
                              group=None if comparison else batch[0]['group'],
                              attribution_id=None if comparison else batch[0]['id'],
                              scale='shared' if comparison else 'individual', crop=[start, end]))
    archive(stage / 'attribution-figures.zip', stage, [stage / view['filename'] for view in views])
    return views

def _attribution(args, stage):
    import numpy as np
    import torch
    from epizoo.inference.seq import run_seq_attribution
    from transformers import AutoTokenizer

    bundle, sources, metadata, model = model_owner.inference_model(args, stage)
    rows, dna_sources, reference = records(args)
    resolved = combinations(args, rows, metadata['groups'])
    by_id = {row['sequence_id']: row for row in rows}
    rows = [by_id[key] for key in dict.fromkeys(key for key, _ in resolved)]
    crops = {row['sequence_id']: _crop(args.get('crop'), len(row['sequence'])) for row in rows}
    device = model_owner._device(args)
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(device)
    tokenizer = AutoTokenizer.from_pretrained(str(model_bundle.config_directory()), trust_remote_code=True)
    settings = dict(max_length=args.get('max_tokens', metadata['max_tokens']), n_steps=args.get('n_steps', 50),
                    smooth_sigma=args.get('smooth_sigma', 1.0), device=device,
                    internal_batch_size=args.get('internal_batch_size', 4))
    analyses, arrays = [], {}
    for index, (sequence_id, group) in enumerate(resolved, 1):
        cancellation_checkpoint()
        row = by_id[sequence_id]
        start, end = crops[sequence_id]
        native = run_seq_attribution(model, tokenizer, row['sequence'], group, metadata['groups'],
                                     crop=(start, end), **settings)
        key = f'attribution-{index}'
        scores, represented, unknown = (native[name] for name in ('full_scores', 'full_represented', 'full_unknown'))
        if not np.isfinite(scores).all() or native['sequence'] != row['sequence'][start:end]:
            raise ValueError('Native attribution returned invalid scores or mismatched DNA.')
        padded = padding_mask(row)
        informative = native['full_informative'] & ~padded
        arrays.update({key + '_scores': scores, key + '_represented': represented, key + '_unknown': unknown,
                       key + '_informative': informative, key + '_padded': padded})
        analyses.append(dict(id=key, sequence_id=sequence_id, group=group, group_index=native['target_cell_type_idx'],
            crop=[start, end], displayed_interval=interval(row, start, end), encoded_tokens=native['token_count'],
            represented_bases=int(represented.sum()), unknown_bases=int(unknown.sum()),
            informative_bases=int(informative.sum()), padded_bases=int(padded.sum())))
    np.savez_compressed(stage / 'attributions.npz', **arrays)
    with (stage / 'sequences.fasta').open('x') as fasta:
        for row in rows:
            fasta.write(">" + row['sequence_id'] + "\n" + row['original_sequence'] + "\n")

    def values():
        for item in analyses:
            key = item['id']
            row = by_id[item['sequence_id']]
            scores, encoded, unknown, informative, padded = profile_arrays(arrays, key, row)
            for i, base in enumerate(row['sequence']):
                location = interval(row, i, i + 1)
                state = ('reference_padding' if padded[i] else 'unknown_token' if unknown[i]
                         else 'informative' if informative[i] else 'outside_encoding')
                yield (key, item['sequence_id'], item['group'], i, base, float(scores[i]),
                       bool(encoded[i]), bool(unknown[i]), bool(informative[i]), bool(padded[i]), state,
                       item['crop'][0] <= i < item['crop'][1], location['chrom'] if location else '',
                       location['start'] if location else '', location['strand'] if location else '')

    model_owner.table(stage / 'attributions.tsv', ('attribution_id', 'sequence_id', 'group', 'sequence_position',
        'base', 'score', 'represented', 'unknown_token', 'informative', 'reference_padding', 'base_state',
        'in_crop', 'chrom', 'genomic_position', 'strand'), values())
    gpu = dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
               peak_reserved_bytes=torch.cuda.max_memory_reserved(device)) if device.startswith('cuda') else {}
    from agent.tools._file_identity import file_sha256
    provenance = dict(method='epizoo.inference.seq.run_seq_attribution', implementation_sha256=file_sha256(getfile(run_seq_attribution)), model_bundle_sha256=next(row['sha256'] for row in sources if row['path'] == str(bundle)), model=metadata,
        reference=reference, query_species=args.get('species') or (reference['species'] if reference else None),
        query_assembly=args.get('assembly') or (reference['assembly'] if reference else None), settings=settings,
        baseline='zero input embeddings', target='native scalar accessibility score for one fixed model group',
        coordinates='zero-based half-open intervals; sequence DNA is in the stated orientation',
        coverage='Represented includes encoded unknown tokens. Informative excludes unknown, unencoded and reference padding. '
                 'Scores retain native full-length smoothing. Only informative positions support attribution or candidate peaks.',
        gpu=gpu, analyses=analyses, sequences=rows)
    views = _figures(stage, rows, analyses, arrays)
    provenance['figure_views'] = views
    sequence.write(stage / 'metadata.json', provenance)
    return dict(n_sequences=len(rows), n_combinations=len(analyses), groups=list(dict.fromkeys(group for _, group in resolved)),
        n_figures=len(views), measurement=metadata['measurement'],
        limitations='Signed model-prediction contributions describe informative bases. Shaded spans show missing nucleotide evidence.'), (
        sources + dna_sources), provenance


def execute(values, execution_identity=None):
    args = sequence.arguments(values)
    return call('sequence_attribution', dict(values=args, execution_identity=execution_identity),
                lambda: model_owner._output(args, execution_identity, KIND, partial(_attribution, args)))


def interpret_regulatory_sequences(output_dir, sequence=None, sequence_path=None, sequence_sha256=None,
        sequence_model_path=None, sequence_model_sha256=None, sequence_model_resource=None, groups=None,
        sequence_ids=None, pairs=None, pair_mode=None, pair_choices=None,
        region=None, strand=None, assembly=None, species=None, genome_resource=None,
        track_manifest_path=None, track_manifest_sha256=None, track_windows=None, crop=None, max_tokens=None,
        n_steps=None, smooth_sigma=None, device=None, internal_batch_size=None, weights_path=None, weights_sha256=None,
        group_embeddings_path=None, group_embeddings_sha256=None, model_config_path=None,
        model_config_sha256=None, model_labels=None, model_measurement=None):
    return execute({key: value for key, value in locals().items() if value is not None})


@owned_verification(KIND)
def verify(path, *, expected_sha256):
    return sequence._verify(path, expected_sha256, KIND)
