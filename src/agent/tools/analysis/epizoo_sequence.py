"""Native EpiZooSeq training and prediction through the sequence publication owner."""

from dataclasses import asdict, fields
import csv
import hashlib
from itertools import repeat
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import time

import numpy as np

from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import AuthorityError, digest
from agent.tools import training_history
from agent.tools._cancellation import cancellation_checkpoint
from agent.tools._file_identity import pins as file_pins
from agent.tools._native_process import call
from agent.tools.data.authority_context import owned_verification
from agent.tools.models import epizoo_sequence as native

from agent.tools.analysis.figure_fonts import save_figure, optional_plot
from .sequence_reference import assembly_labels_match
from . import epizoo_sequence_inputs as inputs, sequence_prediction as shared

TRAIN = 'train_regulatory_sequence_model'
TRAIN_KIND = 'epizoo_sequence_model'
PREDICT_KIND = 'epizoo_sequence_accessibility'
TRACK_KIND = 'epizoo_genomic_accessibility_track'
EVAL_KIND = 'epizoo_sequence_evaluation'
MODEL_TYPE = 'epizoo_sequence_model.v1'
RESOURCE = 'epizoo-sequence-predictor.v1'
COMMON = dict(status=(str,), contract_version=(str,), manifest_path=(str,), manifest_sha256=(str,))
TRAIN_FIELDS = dict(COMMON, model_path=(str,), model_sha256=(str,), measurement=(str,),
                    groups=(list,), n_sequences=(int,), phases=(list,), runtime_seconds=(float,))
PREDICT_FACTS = ('model_family', 'cell_context_species', 'query_species', 'query_assembly',
                 'max_tokens', 'n_truncated')
TRACK_FACTS = ('n_genomic_positions', 'window_size', 'step_size', 'coverage_radius', 'orientation')
PREDICT_FIELDS = dict(COMMON, sequences_path=(str,), sequences_sha256=(str,), scores_path=(str,),
                      scores_sha256=(str,), n_sequences=(int,), n_conditions=(int,),
                      conditions=(list,), measurement=(str,), score_min=(float,), score_max=(float,),
                      limitations=(str,))
EVAL_FIELDS = dict(COMMON, metrics_path=(str,), metrics_sha256=(str,),
                   n_observations=(int,), measurement=(str,), metrics=(list,), limitations=(str,))
PUBLICATIONS = {
    TRAIN_KIND: (TRAIN, 'epizoo-sequence-training.v1',
                 ('model.zip', 'training-log.tsv', training_history.FIGURE, 'training-regions.tsv', 'metadata.json',
                  training_history.TABLE, training_history.SUMMARY),
                 (('model', 'model.zip'),)),
    PREDICT_KIND: (shared.TOOL, 'epizoo-sequence-prediction.v1',
                   ('sequence-records.json', 'sequences.fasta', 'accessibility.tsv',
                    'predictions.npz', 'metadata.json'),
                   (('sequences', 'sequences.fasta'), ('scores', 'accessibility.tsv'))),
    TRACK_KIND: (shared.TOOL, 'epizoo-genomic-track.v1',
                 ('sequence-records.json', 'sequences.fasta', 'accessibility.tsv', 'predictions.npz',
                  'metadata.json', 'genomic-track.tsv', 'genomic-track.npz',
                  'window-orientations.npz'),
                 (('sequences', 'sequences.fasta'), ('scores', 'accessibility.tsv'), ('track', 'genomic-track.tsv'))),
    EVAL_KIND: (shared.EVALUATE, 'epizoo-sequence-evaluation.v1',
                ('epizoo-metrics.json', 'matched-accessibility.tsv'),
                (('metrics', 'epizoo-metrics.json'),)),
}


def publication_type(kind):
    tool, contract, names, outputs = PUBLICATIONS[kind]
    return dict(tool=tool, contract=contract, names=names, outputs=outputs,
                profile=digest(dict(contract=contract, owner='native EpiZooSeq', version=1)))


def _verify(path, expected_sha256, kind):
    return shared._verify(path, expected_sha256, kind)


@owned_verification(TRAIN_KIND)
def verify_training(path, *, expected_sha256):
    return _verify(path, expected_sha256, TRAIN_KIND)


@owned_verification(shared.KIND)
def verify_prediction(path, *, expected_sha256):
    return _verify(path, expected_sha256, PREDICT_KIND)


@owned_verification(shared.KIND)
def verify_track(path, *, expected_sha256):
    return _verify(path, expected_sha256, TRACK_KIND)


@owned_verification(shared.EVAL_KIND)
def verify_evaluation(path, *, expected_sha256):
    return _verify(path, expected_sha256, EVAL_KIND)


VERIFIERS = {TRAIN_KIND: verify_training, PREDICT_KIND: verify_prediction,
             TRACK_KIND: verify_track, EVAL_KIND: verify_evaluation}


def qualify_resource(resource):
    if resource['schema'] != RESOURCE or resource['family'] != 'EpiZooSeq':
        raise ValueError('The resource is not a complete EpiZooSeq predictor')
    native.bundle_metadata(resource['bundle']['path'])


def predictor_entry(lib, library_id):
    entries = [entry for entry in lib.entries() if entry['kind'] == 'sequence_predictor'
               and entry['resource']['family'] == 'EpiZooSeq'
               and library_id in (entry['id'], entry['label'])]
    if len(entries) != 1:
        raise ValueError('Select an exact installed EpiZooSeq model')
    return entries[0]


def selected_model(args, required=True):
    library_id = args.get('sequence_model_resource')
    parent = args.get('sequence_model_path')
    if library_id and parent:
        raise ValueError('Select one sequence model publication or installed model')
    if library_id:
        lib = shared.library()
        entry = predictor_entry(lib, library_id)
        resource = lib.check(entry)
        return resource['bundle']['path'], entry['files']
    if parent:
        sha = args['sequence_model_sha256']
        from agent.tools.data.authority_context import current
        context = current()
        manifest, _ = shared.load(parent, sha)
        if manifest['kind'] != TRAIN_KIND:
            raise ValueError('Select a trained sequence model')
        if context is None or ((str(parent), sha) not in context.accepted and
                context.locations.get((TRAIN_KIND, str(parent)), (None, None))[1] != sha):
            prior = verify_training(parent, expected_sha256=sha)
        else:
            prior = shared.result(manifest, parent, sha)
        sources = file_pins([parent, prior['model_path']])
        if any(pin['sha256'] != (sha if pin['path'] == str(parent) else prior['model_sha256']) for pin in sources):
            raise ValueError('Selected sequence model changed')
        return prior['model_path'], sources
    if required:
        raise ValueError('Select a trained EpiZooSeq model with fixed group embeddings')
    return None, []


def external_metadata(args, context=None, *, training=False):
    from .model_inputs import configuration, ordered, need
    from agent.orchestration.scientific_inputs import ScientificInputRequired, parameter_requirements
    if args.get('sequence_model_path') or args.get('sequence_model_resource'):
        raise ValueError('Select one sequence model source')
    path = args['weights_path']
    config = configuration(args)
    metadata = native.bundle_metadata(path, optional=True, config=config)
    if metadata:
        ordered(args.get('model_labels'), metadata['groups'])
        if args.get('group_embeddings_path'):
            raise ValueError('The selected bundle already supplies fixed group embeddings.')
        if args.get('model_measurement', metadata['measurement']) != metadata['measurement']:
            raise ValueError('Declared measurement differs from the selected model.')
        return metadata
    if not args.get('group_embeddings_path') and context:
        raise ScientificInputRequired(*parameter_requirements(context.tool,('group_embeddings_path',)),bindings=args)
    groups = ordered(args.get('model_labels'), config.get('groups'), args.get('groups') if training else None)
    if not groups:
        need(args,'model_labels','Enter group labels in the order of the fixed embedding rows.')
    measurement = args.get('model_measurement') or config.get('measurement') or (args.get('measurement') if training else None)
    if not measurement:
        need(args,'model_measurement','What measurement does the model predict?')
    return dict(groups=groups, measurement=measurement, cell_context_species=config.get('cell_context_species','unknown'),
                architecture=config['architecture'], max_tokens=config.get('max_tokens',512))


def model_source(args, *, training=False):
    if not args.get('weights_path'):
        path, sources = selected_model(args, required=not training)
        return path, sources, native.bundle_metadata(path) if path else None
    from .model_inputs import attachments
    expected = attachments(args,'group_embeddings')
    sources = file_pins(expected)
    if any(row['sha256'] != expected[row['path']] for row in sources):
        raise ValueError('Selected sequence model files changed')
    return args['weights_path'], sources, external_metadata(args, training=training)


def restore_model(args, path, metadata):
    if 'tokenizer' in metadata:
        return native.load_bundle(path, metadata)
    embeddings = np.load(args['group_embeddings_path'],allow_pickle=False)
    if len(embeddings) != len(metadata['groups']):
        raise ValueError('Fixed embedding rows differ from the model group axis')
    return native.build_model(embeddings,metadata['architecture'],checkpoint=path)


def inference_model(args):
    path, sources, metadata = model_source(args)
    return path, sources, metadata, restore_model(args, path, metadata)


def _device(args):
    from epizoo.inference.utils import get_device

    device = args.get('device')
    return str(get_device(device.lower() if isinstance(device, str) else device))


def _batch(args, device, max_tokens):
    # Conservative defaults for the pinned backbone. The researcher can
    # supply a qualified batch size for the actual token lengths and device.
    return args.get('batch_size', max(1, min(16, 4096 // max_tokens))
                    if device.startswith('cuda') else 4)


def table(path, columns, rows):
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(columns)
        writer.writerows(rows)


def _output(args, execution_identity, kind, operation):
    if kind == TRAIN_KIND:
        from matplotlib import use
        use('Agg')
    start = time.monotonic()
    root = Path(args['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError('EpiZooSeq requires an empty result directory')
    definition = shared.publication_type(kind)
    with TemporaryDirectory(prefix='.epizoo-seq-', dir=root) as work:
        stage = Path(work)
        summary, sources, provenance = operation(stage)
        cancellation_checkpoint()
        sources = sorted({r['path']: r for r in sources}.values(), key=lambda r: r['path'])
        if file_pins(r['path'] for r in sources) != sources:
            raise AuthorityError('A captured EpiZooSeq source changed during processing')
        elapsed = time.monotonic() - start
        provenance['runtime'] = dict(completion='succeeded', seconds=elapsed)
        if kind == TRAIN_KIND:
            summary['runtime_seconds'] = elapsed
        if kind == EVAL_KIND:
            summary['n_figures'] = int((stage/'evaluation.png').exists())
        names = definition['names'] + shared.sequence_figure_names(kind, summary)
        for name in names:
            os.link(stage / name, root / name)
    contract = definition['contract']
    return shared.publish(args, execution_identity, kind, contract,
                          dict(summary, status='success', contract_version=contract),
                          sources, names, provenance)


def _train_phase(model, loader, stage, name, options, measurements=None):
    """Observe native optimizer steps and native epoch logs without changing the update."""
    from epizoo.train.loss import CosineMSELogLoss
    from epizoo.train.seq import EpiZooSeqTrainConfig, EpiZooSeqTrainer
    from agent.tools.training_progress import observe_trainer

    history = []
    phase_counts = {}

    class ObservedTrainer(EpiZooSeqTrainer):
        def _updated(self, optimizer, args, kwargs):
            super()._updated(optimizer, args, kwargs)
            phase_counts[self.phase_name]['updates'] += 1

        def train_step(self, batch):
            cancellation_checkpoint()
            phase_counts[self.phase_name]['attempted'] += 1
            return super().train_step(batch)

        def _train_epoch(self, epoch):
            self.phase_name = name if name == 'specialization' else (
                'warmup' if epoch < self.cfg.warmup_epochs else 'joint')
            phase_counts.setdefault(self.phase_name, dict(updates=0, attempted=0))
            return super()._train_epoch(epoch)

        def _log_epoch(self, epoch, out):
            super()._log_epoch(epoch, out)
            history.append(dict(phase=self.phase_name, epoch=epoch + 1,
                                loss=out['loss'], **phase_counts[self.phase_name]))

    config = EpiZooSeqTrainConfig(output_dir=str(stage / name), **options)
    if not (0 <= config.warmup_epochs <= config.epochs and config.epochs > 0
            and config.keep_last >= 1 and config.save_epochs >= 1):
        raise ValueError('Invalid EpiZooSeq epoch or checkpoint-retention settings')
    trainer = ObservedTrainer(model, loader, config, CosineMSELogLoss(
        max_weight=config.loss_max_weight, multiplier=config.loss_multiplier))
    observe_trainer(trainer, stage, history=measurements)
    model = trainer.train()
    if measurements is not None:
        # Specialization restarts the native step counter.
        measurements.step_offset += trainer.global_step
    filename = f'step_{trainer.global_step}.pth' if trainer.finished_early else f'epoch_{config.epochs}.pth'
    checkpoint = stage / name / filename
    if not checkpoint.exists():
        trainer.save_checkpoint(checkpoint.name)
    with open(trainer.log_path, encoding='utf-8') as stream:
        native_log = list(csv.DictReader(stream))
    effective = asdict(config)
    effective.pop('output_dir')
    return model, checkpoint, history, phase_counts, native_log, effective


TRAINING_FIELDS = ('epochs', 'warmup_epochs', 'lr_head_warmup', 'lr_head', 'lr_backbone')


def training_settings(args, previous):
    from epizoo.train.seq import EpiZooSeqTrainConfig
    settings = args.get('training_options', {})
    allowed = {field.name for field in fields(EpiZooSeqTrainConfig)} - {'output_dir', 'log_file', 'device'}
    if settings.keys() - allowed:
        raise ValueError('Unsupported native training options')
    # Existing predictors normally start joint training immediately.
    defaults = {key:getattr(EpiZooSeqTrainConfig, key) for key in TRAINING_FIELDS}
    defaults['lr_backbone'] = 1e-5
    if previous:
        defaults['warmup_epochs'] = 0
    return defaults | settings | {k:args[k] for k in TRAINING_FIELDS if k in args}


def training_review(args):
    previous = args.get('weights_path') or args.get('sequence_model_path') or args.get('sequence_model_resource')
    settings = training_settings(args, previous)
    device = _device(args)
    review = {key:settings[key] for key in TRAINING_FIELDS}
    review.update(batch_size=_batch(args,device,args.get('max_tokens',512)), device=device,
                  seed=args.get('seed',0), shuffle=args.get('shuffle', False))
    if any(k in args for k in ('specialization_epochs','specialization_key','specialization_path')):
        review['specialization_epochs'] = args.get('specialization_epochs')
    return review


def _train(args, stage):
    import torch
    from agent.tools.training_progress import current as attempt, phase

    seed = args.get('seed', 0)
    phase('preparing_data')
    parent_path, sources, previous = model_source(args, training=True)
    if sum(bool(v) for v in (previous, args.get('seam_resource'), args.get('seam_weights_path'))) > 1:
        raise ValueError('Select one SEAM or EpiZooSeq starting model.')
    if previous and 'groups' in args and inputs.selection(args['groups']) != previous['groups']:
        raise ValueError('Continued training uses the model’s exact ordered fixed groups')
    var, targets, groups, embeddings, measurement, evidence, data_sources = inputs.training_data(args, stage, previous)
    sources.extend(data_sources)
    if args.get('region_ids') is not None:
        selection = inputs.selection(args['region_ids'])
        indices = var.index.get_indexer(selection)
        if len(set(selection)) != len(selection) or not len(selection) or (indices < 0).any():
            raise ValueError('Select unique training dataset region IDs present in the actual peak matrix')
        var, targets = var.iloc[indices], targets[indices]
    sequences, intervals, genome, reference_pins = inputs.regions(args, var, evidence['source_assembly'])
    sources.extend(reference_pins)
    split = inputs.split_regions(args, var, intervals)
    special = np.zeros(len(var), dtype=bool)
    separate_specialization = args.get('specialization_path')
    if separate_specialization and ('specialization_key' in args or 'specialization_epochs' not in args):
        raise ValueError('Specify specialization epochs and one specialization dataset or feature annotation')
    if 'specialization_epochs' in args and not separate_specialization:
        key = args.get('specialization_key')
        if key is None or key not in var:
            raise ValueError('Select the feature annotation identifying cell-group-specific peaks')
        selected = args.get('specialization_value', True)
        special = np.asarray(var[key] == selected) & (split == 'train')
        if not special.any():
            raise ValueError('No cell-group-specific peaks are selected in the training partition')
    max_tokens = args.get('max_tokens', previous['max_tokens'] if previous else 512)
    device = _device(args)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(device)

    phase('loading_model')
    if previous:
        model = restore_model(args, parent_path, previous)
    elif seam := args.get('seam_weights_path'):
        pin, = file_pins([seam])
        if pin['sha256'] != args['seam_weights_sha256']:
            raise ValueError('SEAM weights changed')
        sources.append(pin)
        model = native.build_model(embeddings, {}, seam=seam)
    else:
        lib = shared.library()
        matches = [entry for entry in lib.entries() if entry['kind'] == 'seam'
                   and args.get('seam_resource', entry['id']) in (entry['id'], entry['label'])]
        if len(matches) != 1:
            raise ValueError('Select a qualified installed pretrained SEAM resource')
        entry, = matches
        resource = lib.check(entry)
        sources.extend(entry['files'])
        model = native.build_model(embeddings, {}, seam=resource['checkpoint']['path'])
    settings = training_settings(args, previous)
    settings['device'] = device
    train_mask = split == 'train'
    phases = [('standard', [s for s, use in zip(sequences, train_mask) if use], targets[train_mask], settings)]
    specialization_rows = []
    if 'specialization_epochs' in args:
        if separate_specialization:
            special_args = {**args, 'accessibility_path': separate_specialization,
                            'accessibility_sha256': args.get('specialization_sha256')}
            spec_var, spec_targets, _, _, _, spec_evidence, spec_sources = inputs.training_data(
                special_args, stage, dict(groups=groups, measurement=measurement))
            spec_seqs, spec_intervals, _, spec_ref = inputs.regions(
                special_args, spec_var, spec_evidence['source_assembly'])
            spec_split = inputs.split_regions(special_args, spec_var, spec_intervals)
            held_out = {interval for interval, category in zip(intervals, split) if category != 'train'}
            selected = np.asarray([category == 'train' and interval not in held_out
                                   for category, interval in zip(spec_split, spec_intervals)])
            if not selected.any():
                raise ValueError('The specialization source has no eligible training intervals')
            specialization_rows = [
                (str(region), *interval, str(category), bool(include), 'specialization',
                 hashlib.sha256(sequence.encode('ascii')).hexdigest())
                for region, interval, category, include, sequence in
                zip(spec_var.index, spec_intervals, spec_split, selected, spec_seqs)]
            spec_seqs = [s for s, include in zip(spec_seqs, selected) if include]
            spec_targets = spec_targets[selected]
            evidence['specialization_source'] = spec_evidence
            sources.extend(spec_sources + spec_ref)
        else:
            spec_seqs = [s for s, use in zip(sequences, special) if use]
            spec_targets = targets[special]
        phases.append(('specialization', spec_seqs, spec_targets,
                       dict(settings, epochs=args['specialization_epochs'], warmup_epochs=0)))
    measurements = training_history.TrainingHistory(stage, attempt())
    histories, phase_summaries, effective, native_logs = [], [], {}, {}
    batch_size = _batch(args, device, max_tokens)
    # Specialization uses its own loader and restarts the native step counter.
    measurements.requested_iterations = sum(
        ((len(seqs) + batch_size - 1) // batch_size) * opts['epochs']
        for _, seqs, _, opts in phases)
    for name, phase_sequences, phase_targets, options in phases:
        loader = native.loader(phase_sequences, targets=phase_targets, max_tokens=max_tokens,
                               batch_size=batch_size,
                               shuffle=args.get('shuffle', False), seed=seed)
        model, checkpoint, history, counts, log, config = _train_phase(model, loader, stage, name, options, measurements)
        histories.extend(history)
        for subphase, counter in counts.items():
            phase_summaries.append(dict(phase=subphase, skipped=counter['attempted'] - counter['updates'], **counter))
        effective[name] = config
        native_logs[name] = log
        if measurements.completion:
            break
    phase('saving_checkpoint')
    species = previous['cell_context_species'] if previous else evidence['embedding_context'].get('species', args.get('species'))
    metadata = native.save_bundle(stage / 'model.zip', model, checkpoint, groups, measurement, species, max_tokens)
    table(stage / 'training-log.tsv', ('phase', 'epoch', 'loss', 'attempted', 'updates'),
          ((r['phase'], r['epoch'], r['loss'], r['attempted'], r['updates']) for r in histories))
    primary_rows = [(region, *interval, label, bool(selected), 'standard',
                     hashlib.sha256(dna.encode('ascii')).hexdigest())
                    for region, interval, label, selected, dna in zip(var.index, intervals, split, special, sequences)]
    table(stage / 'training-regions.tsv',
          ('region_id', 'chrom', 'start', 'end', 'split', 'specialization', 'source', 'sequence_sha256'),
          (*primary_rows, *specialization_rows))
    training_summary = training_history.publish(stage, dict(
        requested_iterations=measurements.requested_iterations, **measurements.completion,
        executed_iterations=sum(p['attempted'] for p in phase_summaries),
        optimizer_updates=sum(p['updates'] for p in phase_summaries),
        amp_skipped_updates=sum(p['skipped'] for p in phase_summaries)))
    evidence.update(model=metadata, training=effective, native_training_logs=native_logs,
                    phases=phase_summaries, batch_size=batch_size,
                    seed=seed, shuffle=args.get('shuffle', False),
                    reference=dict(assembly=genome['assembly'], species=genome['species'],
                                   fasta_sha256=genome['genome']['fasta']['sha256']),
                    splits={k: int(np.count_nonzero(split == k)) for k in ('train', 'validation', 'test')},
                    cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.startswith('cuda') else None)
    shared.write(stage / 'metadata.json', _serialize(evidence))
    return (dict(groups=groups, measurement=measurement, phases=phase_summaries,
                 n_sequences=len(sequences)),
            sources, dict(model=metadata, reference=genome, training_summary=training_summary))


def train_regulatory_sequence_model(output_dir, input_path=None, embedding_path=None,
        accessibility_path=None, accessibility_sha256=None, group_key=None, groups=None, accessibility_group_key=None,
        measurement=None, matrix_semantics=None, count_slot=None, normalize_peaks=None, species=None, assembly=None, sequence_species=None,
        genome_resource=None,
        coordinate_source=None, coordinate_system=None, feature_chrom_key=None, feature_start_key=None,
        feature_end_key=None, split_mode=None, split_key=None, validation_chromosomes=None, test_chromosomes=None,
        region_ids=None, specialization_epochs=None, specialization_key=None, specialization_value=None,
        specialization_path=None, specialization_sha256=None,
        weights_path=None, weights_sha256=None, model_config_path=None, model_config_sha256=None,
        group_embeddings_path=None, group_embeddings_sha256=None, model_labels=None, model_measurement=None,
        seam_weights_path=None, seam_weights_sha256=None, seam_resource=None, sequence_model_path=None, sequence_model_sha256=None, sequence_model_resource=None,
        representation_trained_model_path=None, representation_trained_model_sha256=None,
        representation_model_resource_id=None, representation_batch_size=None, representation_max_length=None,
        representation_device=None, representation_model_dtype=None, representation_assembly=None,
        epochs=None, warmup_epochs=None, lr_head_warmup=None, lr_head=None, lr_backbone=None, training_options=None,
        max_tokens=None, batch_size=None, device=None, seed=None, shuffle=None):
    return execute(TRAIN_KIND, {key: value for key, value in locals().items() if value is not None})


def execute(kind, values, execution_identity=None):
    args = shared.arguments(_serialize(values))
    if args.get('max_tokens', 512) < 2 or args.get('batch_size', 1) < 1:
        raise ValueError('Supply a positive batch size and at least two tokenizer tokens')
    if kind == PREDICT_KIND and args.get('region'):
        kind = TRACK_KIND
    operation = {TRAIN_KIND: _train, PREDICT_KIND: _predict, TRACK_KIND: _predict, EVAL_KIND: _evaluate}[kind]
    return call('epizoo_sequence', dict(kind=kind, values=args, execution_identity=execution_identity),
                lambda: _output(args, execution_identity, kind, lambda stage: operation(args, stage)))


def _native_track(args, model, group_indices, device, tokens):
    from epizoo.data.ccre import parse_region
    from epizoo.inference.track import predict_genomic_track
    from .sequence_reference import resolve_genome

    if args.get('sequence') is not None or args.get('sequence_path') is not None:
        raise ValueError('Select one continuous interval or DNA source')
    chrom, start, end = parse_region(args['region'])
    genome, entry = resolve_genome(args.get('assembly'), args.get('species'), args.get('genome_resource'))
    reference = genome['genome']
    settings = {name: args[name] for name in ('window_size', 'step_size', 'coverage_radius',
                                            'batch_size', 'use_amp') if name in args}
    result = predict_genomic_track(model, (reference['fasta']['path'], reference['fai']['path']),
                                   chrom, start, end, group_indices=group_indices, max_tokens=tokens,
                                   device=device, **settings)
    rows = []
    for i, (center, left, right, sequence, count) in enumerate(zip(
            result['centers'], result['starts'], result['ends'],
            result['forward_sequences'], result['forward_token_counts']), 1):
        rows.append(dict(sequence_id=f'sequence-{i}', ordinal=i, sequence=str(sequence), center=int(center),
                         original_header=f'{chrom}:{left}-{right}',
                         sequence_sha256=hashlib.sha256(sequence.encode('ascii')).hexdigest(),
                         interval=dict(chrom=chrom, start=int(left), end=int(right), strand='+',
                                       coordinates='zero-based half-open'),
                         tokens_before_truncation=int(count), tokens_used=min(tokens, int(count)),
                         truncated=bool(count > tokens)))
    return rows, entry['files'], genome, result


def _publish_track(stage, track, groups, measurement):
    positions, coverage, scores = (track[key] for key in ('positions', 'coverage', 'accessibility'))
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError('Native EpiZooSeq returned invalid genomic accessibility values')
    np.savez_compressed(stage / 'genomic-track.npz', chrom=track['chrom'], positions=positions,
                        scores=scores, coverage=coverage, groups=np.array(groups))
    np.savez_compressed(stage / 'window-orientations.npz', groups=np.array(groups), **{
        name: track[name] for name in ('centers', 'starts', 'ends', 'forward_sequences', 'reverse_sequences',
                                       'forward_predictions', 'reverse_predictions', 'averaged_predictions',
                                       'forward_token_counts', 'reverse_token_counts')})
    table(stage / 'genomic-track.tsv',
          ('chrom', 'position', 'covering_windows', 'group', 'measurement', 'predicted_accessibility'),
          ((track['chrom'], int(pos), int(count), group, measurement, float(signal))
           for pos, count, row in zip(positions, coverage, scores) for group, signal in zip(groups, row)))


def _predict(args, stage):
    import torch
    from epizoo.inference.seq import predict_seq_accessibility

    if args.get('head') not in (None, 'continuous'):
        raise ValueError('EpiZooSeq has a continuous accessibility output')
    model_path, model_sources, metadata, model = inference_model(args)
    all_groups = metadata['groups']
    if args.get('condition') and args.get('groups') is not None:
        raise ValueError('Select either one condition or an ordered group subset')
    groups = inputs.groups_from(np.array(all_groups), args.get('groups') if 'groups' in args else
                               ([args['condition']] if args.get('condition') else None))
    indices = [all_groups.index(group) for group in groups]
    tokens = args.get('max_tokens', metadata['max_tokens'])
    device = _device(args)
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(device)
    track = None
    if args.get('region'):
        rows, sources, reference, track = _native_track(args, model, indices, device, tokens)
        scores = track['averaged_predictions']
        _publish_track(stage, track, groups, metadata['measurement'])
        batch_size, use_amp = track['batch_size'], track['use_amp']
    else:
        if any(key in args for key in ('window_size', 'step_size', 'coverage_radius')):
            raise ValueError('Sliding-window parameters require the continuous genomic interval')
        rows, sources, reference = shared.records(args, epizoo=True, max_records=100000)
        batch_size, use_amp = _batch(args, device, tokens), args.get('use_amp', True)
        loader = native.loader([r['sequence'] for r in rows], max_tokens=tokens, batch_size=batch_size)
        for start in range(0, len(rows), 256):
            block = rows[start:start + 256]
            encoded = loader.dataset.tokenizer([r['sequence'] for r in block],
                                               padding=False, truncation=False, verbose=False)
            for row, ids in zip(block, encoded['input_ids']):
                row.update(tokens_before_truncation=len(ids), tokens_used=min(tokens, len(ids)),
                           truncated=len(ids) > tokens)
        prediction = predict_seq_accessibility(model, loader, device=device, use_amp=use_amp, show_progress=False)
        scores = np.asarray(prediction['preds'])[:, indices]
    if scores.shape != (len(rows), len(groups)) or not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError('Native EpiZooSeq returned invalid continuous accessibility values')
    np.savez(stage / 'predictions.npz', scores=scores, groups=np.array(groups))
    shared.write(stage / 'sequence-records.json', [
        {key: value for key, value in row.items() if key not in ('sequence', 'original_sequence')}
        for row in rows])
    with (stage / 'sequences.fasta').open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(f">{row['sequence_id']} {row['original_header']}\n{row['sequence']}\n")
    columns = ('sequence_id', 'original_header', 'sequence_sha256', 'chrom', 'start', 'end', 'strand',
               'group', 'measurement', 'predicted_accessibility')
    table(stage / 'accessibility.tsv', columns,
          ((row['sequence_id'], row['original_header'], row['sequence_sha256'],
            *(row.get('interval', {}).get(key, '') for key in ('chrom', 'start', 'end', 'strand')),
            group, metadata['measurement'], float(score))
           for row, values in zip(rows, scores) for group, score in zip(groups, values)))
    if args.get('plot'):
        with optional_plot(stage):
            _plot_prediction(stage, groups, rows, scores, track)
    # Original reference identity is independent of the fixed model cell context.
    queried = None
    if reference:
        from .sequence_reference import genome_species_names

        if not assembly_labels_match((args.get('assembly', reference['assembly']), reference['assembly'])):
            raise ValueError('Declared DNA assembly differs from the exact accepted reference')
        if args.get('species') and args['species'] not in genome_species_names(reference['species']):
            raise ValueError('Declared DNA species differs from the exact accepted reference')
        queried = dict(assembly=reference['assembly'], species=reference['species'],
                       fasta_sha256=reference['genome']['fasta']['sha256'] if 'genome' in reference
                       else reference['fasta_sha256'])
    elif args.get('species'):
        queried = dict(species=args['species'], assembly=args.get('assembly'), provenance='researcher declaration')
    track_settings = None
    if track is not None:
        from epizoo.inference import track as native_track

        track_settings = {key: track[key] for key in ('window_size', 'step_size', 'coverage_radius')}
        track_settings.update(interval=args['region'], n_genomic_positions=len(track['positions']),
                              uncovered_positions=int(np.count_nonzero(track['coverage'] == 0)),
                              orientation='forward_and_reverse_complement_mean',
                              coverage='ordered slice sums divided by the window count; uncovered positions are zero',
                              coordinates='zero-based half-open interval; one value at every integer position',
                              native_function='epizoo.inference.track.predict_genomic_track',
                              implementation_sha256=file_pins([native_track.__file__])[0]['sha256'])
    shared.write(stage / 'metadata.json', dict(model=metadata, queried_dna=queried, selected_groups=groups,
                 max_tokens=tokens, n_truncated=sum(r['truncated'] for r in rows),
                 batch_size=batch_size, device=device, use_amp=use_amp,
                 cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.startswith('cuda') else None,
                 genomic_track=track_settings))
    result = dict(n_sequences=len(rows), n_conditions=len(groups), n_figures=int((stage/'accessibility.png').exists()), conditions=groups,
                  model_family='EpiZooSeq', cell_context_species=metadata['cell_context_species'],
                  query_species=None if queried is None else queried['species'],
                  query_assembly=None if queried is None else queried['assembly'],
                  max_tokens=tokens, n_truncated=sum(row['truncated'] for row in rows),
                  measurement=metadata['measurement'], score_min=float(scores.min()), score_max=float(scores.max()),
                  limitations='Continuous sequence accessibility in the trained cell-group context. '
                              'Cross-species values transfer that context to the queried DNA.')
    if track_settings is not None:
        result.update({key: track_settings[key] for key in TRACK_FACTS})
    return result, [*sources, *model_sources], dict(model=metadata, reference=queried, genomic_track=track_settings)


def _plot_prediction(stage, groups, rows, scores, track):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(max(6, min(15, len(groups) * 0.5)), 5), layout='constrained')
    ax = fig.subplots()
    if track is not None:
        for group, signal in zip(groups, track['accessibility'].T):
            ax.plot(track['positions'], signal, label=group)
        ax.set(xlabel=f"{track['chrom']} position (bp)", ylabel='Aggregated predicted accessibility')
        ax.legend(ncol=min(4, len(groups)), fontsize=8)
    else:
        visible = min(30, len(rows))
        image = ax.imshow(scores[:visible], aspect='auto', cmap='viridis')
        ax.set_xticks(range(len(groups)), groups, rotation=90)
        ax.set_yticks(range(visible), [r['sequence_id'] for r in rows[:visible]], fontsize=7)
        fig.colorbar(image, ax=ax, label='Predicted accessibility')
        ax.set_title(f'EpiZooSeq · {visible} of {len(rows)} sequences')
    save_figure(fig, stage / 'accessibility.png', dpi=140)


def _axis_stat(frame):
    from scipy.stats import pearsonr

    pred, truth = (np.log1p(1000 * np.maximum(frame[column].to_numpy(dtype=float), 0))
                   for column in ('predicted', 'observed'))
    value = None
    if len(pred) >= 2 and np.ptp(pred) > 0 and np.ptp(truth) > 0:
        value = float(pearsonr(pred, truth).statistic)
    return dict(n=len(pred), pcc=value)


def _global_stat(frame):
    from epizoo.metrics.correlations import pearson_corr_log

    p, y = (frame[key].to_numpy(dtype=np.float32) for key in ('predicted', 'observed'))
    p_log, y_log = (np.log1p(1000 * np.maximum(values, 0)) for values in (p, y))
    pcc = float(pearson_corr_log(p, y)) if len(p) >= 2 and np.ptp(p_log) > 0 and np.ptp(y_log) > 0 else None
    return dict(n=len(p), pcc=pcc)


def _distribution(statistics):
    valid = [stat['pcc'] for stat in statistics if stat['pcc'] is not None]
    return dict(n=len(statistics), defined=len(valid), mean=float(np.mean(valid)) if valid else None,
                median=float(np.median(valid)) if valid else None)


def _identity_maps(rows):
    from collections import defaultdict

    by_coord, by_header = defaultdict(list), defaultdict(list)
    for row in rows:
        by_header[row['original_header']].append(row['sequence_id'])
        interval = row.get('interval')
        if interval:
            by_coord[tuple(interval[key] for key in ('chrom', 'start', 'end'))].append(row['sequence_id'])
    return by_coord, by_header


def _h5ad_observations(args, path, rows, query, measurement):
    import anndata as ad
    from scipy import sparse

    source = ad.read_h5ad(path, backed='r')
    try:
        if not source.var_names.is_unique:
            raise ValueError('Observed feature identities must be unique')
        source_assembly = source.uns.get('assembly')
        observed_assembly = args.get('observed_assembly') or source_assembly
        if not query or not observed_assembly or not assembly_labels_match((
                observed_assembly, query['assembly'], source_assembly or observed_assembly)):
            raise ValueError('Declare the matching assembly of the observed matrix')
        source_measurement = source.uns.get('matrix_semantics')
        declared = args.get('observed_measurement') or source_measurement
        if declared != measurement or (source_measurement and declared != source_measurement):
            raise ValueError('The observed accessibility measurement must match the trained model target')
        group_values = inputs.labels(source.obs, args.get('observed_group_key'))
        if len(set(group_values)) != len(group_values):
            raise ValueError('Observed matrix requires one row per group identity')
        from .sequence_reference import coordinates

        var = source.var
        intervals, _ = coordinates(var, inputs.coordinate_columns(var, dict(
            coordinate_system=args.get('observed_coordinate_system', 'zero_based_half_open'))))
        index, headers = _identity_maps(rows)
        matches = []
        groups = set(args['_prediction_groups'])
        for i, interval in enumerate(intervals):
            choices = index.get(interval, ())
            if len(choices) > 1:
                choices = [candidate for candidate in choices if candidate in headers.get(var.index[i], ())]
            if len(choices) == 1:
                matches.append((i, choices[0]))
            elif choices:
                raise ValueError('Observed intervals have ambiguous sequence identities')
        if not matches:
            raise ValueError('No compatible exact genomic matches in the observed matrix')
        matrix = source.X
        if matrix is None:
            raise ValueError('The observed H5AD must contain its group-by-region signal in X')
        columns, ids = zip(*matches)
        cohort_keys = var[args['observed_peak_set_key']].astype('string') if args.get('observed_peak_set_key') else None
        for i, group in enumerate(group_values):
            if group not in groups:
                continue
            signal = matrix[i, list(columns)]
            if sparse.issparse(signal):
                signal = signal.toarray()
            for col, sequence, value in zip(columns, ids, np.asarray(signal).ravel()):
                yield dict(sequence_id=sequence, condition=group, measurement=declared, value=value,
                           provenance='group-level H5AD X', peak_set='' if cohort_keys is None
                           else str(cohort_keys.iloc[col]))
    finally:
        source.file.close()


def _evaluate_track(args, stage, base, parent, prediction, path, bigwig):
    from epizoo.inference.track import compare_genomic_track, read_genomic_bigwig

    assembly = parent['provenance']['reference']['assembly']
    with np.load(base / 'genomic-track.npz', allow_pickle=False) as track:
        chrom = track['chrom'].item()
        positions, scores, groups = track['positions'], track['scores'], track['groups'].tolist()
    start, end = int(positions[0]), int(positions[-1]) + 1
    group_indices = {group: i for i, group in enumerate(groups)}
    if bigwig:
        group = args.get('observed_group') or (groups[0] if len(groups) == 1 else None)
        observed_measurement = args.get('observed_measurement')
        if group not in group_indices or not observed_measurement or not assembly_labels_match((args.get('observed_assembly'), assembly)):
            raise ValueError('Declare the BigWig assembly, measured signal and corresponding model group')
        observed = read_genomic_bigwig(path, chrom, start, end)
        matched = {group: (positions, observed, observed_measurement)}
        missing_policy = 'BigWig positions without stored values are zero, as in Figure 6e–f'
    else:
        by_group = {}
        assemblies = {assembly}
        with open(path, encoding='utf-8', newline='') as stream:
            for row in csv.DictReader(stream, delimiter='\t'):
                coordinate = int(row['position'])
                group = row.get('condition') or args.get('observed_group')
                measurement = row.get('measurement') or args.get('observed_measurement')
                if (group not in group_indices or not measurement or row.get('chrom') != chrom
                        or not start <= coordinate < end):
                    raise ValueError('Match the observed position, assembly, group and measurement to the accepted track')
                assemblies.add(row.get("assembly") or args.get("observed_assembly"))
                values, label = by_group.setdefault(group, ({}, measurement))
                if label != measurement or coordinate in values:
                    raise ValueError('Supply one observed signal per group and position in a consistent measurement')
                values[coordinate] = float(row['value'])
        if not assembly_labels_match(assemblies):
            raise ValueError('Match the observed assembly to the accepted track')
        matched = {group: (np.array(sorted(values)), np.array([values[pos] for pos in sorted(values)]), label)
                   for group, (values, label) in by_group.items()}
        missing_policy = 'Use only explicitly matched TSV positions'
    if not matched:
        raise ValueError('Supply observed genomic positions for the accepted track')

    metrics, rows = [], []
    for group, (coordinates, observed, measurement) in matched.items():
        predicted = scores[coordinates - start, group_indices[group]]
        stats = compare_genomic_track(predicted, observed)
        metrics.append(dict(group=group, observed_measurement=measurement, **stats))
        rows.append((group, coordinates, observed, predicted))
    table(stage / 'matched-accessibility.tsv', ('chrom', 'position', 'group', 'observed', 'predicted'),
          (row for group, x, y, p in rows for row in zip(repeat(chrom), x, repeat(group), y, p)))
    if args.get('plot', True):
        with optional_plot(stage):
            save_figure(track_figure(rows, chrom), stage / 'evaluation.png', dpi=140)
    n_observations = sum(row['n'] for row in metrics)
    measurement = prediction['measurement']
    shared.write(stage / 'epizoo-metrics.json', dict(evaluation_level='genomic_position',
                 transform='log1p(x)', assembly=assembly, chrom=chrom, n_observations=n_observations,
                 predicted_measurement=measurement, missing_observed_signal=missing_policy, metrics=metrics))
    return dict(n_observations=n_observations, measurement=measurement, metrics=metrics, evaluation_level='genomic_position',
                limitations='Genomic-position Pearson r after log1p for each matched group. ' + missing_policy)


def track_figure(rows, chrom):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(10, 3 * len(rows)), layout='constrained')
    for ax, (group, coordinates, observed, predicted) in zip(fig.subplots(len(rows), 1, squeeze=False).flat, rows):
        ax.plot(coordinates, predicted, label='Predicted')
        observed_axis = ax.twinx()
        observed_axis.plot(coordinates, observed, color='C1', alpha=.7, label='Observed')
        observed_axis.set_ylabel('Observed signal', color='C1')
        ax.set(xlabel=f'{chrom} position (bp)', ylabel='Predicted accessibility', title=group)
    return fig


def _observed_track_format(path):
    with open(path, 'rb') as stream:
        magic = stream.read(4)
        if magic in (b'\x26\xfc\x8f\x88', b'\x88\x8f\xfc\x26'):
            return 'bigwig'
        header = (magic + stream.readline(16384)).split(b'\t')
        return 'position_tsv' if b'position' in {field.strip() for field in header} else None


def _evaluate(args, stage):
    import pandas as pd
    parent_path, sha = args['prediction_manifest_path'], args['prediction_manifest_sha256']
    parent, _ = shared.load(parent_path, sha)
    prediction = VERIFIERS[parent['kind']](parent_path, expected_sha256=sha)
    pin = inputs.pin(args, 'observations')
    path = pin['path']
    base = Path(parent_path).parent
    observed_format = _observed_track_format(path)
    if observed_format is not None:
        if parent['kind'] != TRACK_KIND:
            raise ValueError('Genomic-position observations require an accepted continuous track')
        result = _evaluate_track(args, stage, base, parent, prediction, path, observed_format == 'bigwig')
        sources = [*parent['files'], *file_pins([parent_path]), pin]
        return result, sources, dict(prediction_manifest_sha256=sha, evaluation_level='genomic_position')
    rows = shared.read(base / 'sequence-records.json')
    with np.load(base / 'predictions.npz', allow_pickle=False) as data:
        groups = data['groups'].tolist()
        values = data['scores']
    measurement = prediction['measurement']
    query = parent['provenance'].get('reference')
    import h5py
    if h5py.is_hdf5(path):
        observations = _h5ad_observations(dict(args, _prediction_groups=groups), path, rows, query, measurement)
        allow_id_only = True
    else:
        def observations_from_table():
            with open(path, encoding='utf-8', newline='') as stream:
                reader = csv.DictReader(stream, delimiter='\t')
                if not {'condition', 'measurement', 'value', 'provenance'} <= set(reader.fieldnames or ()):
                    raise ValueError('Observed TSV requires condition, measurement, value and provenance')
                yield from reader
        observations = observations_from_table()
        allow_id_only = False
    row_positions = {row['sequence_id']: i for i, row in enumerate(rows)}
    group_positions = {group: i for i, group in enumerate(groups)}
    by_coord, _ = _identity_maps(rows)
    matched, pairs, assemblies = [], set(), set()
    for obs in observations:
        sequence_id = obs.get('sequence_id')
        coordinate = all(obs.get(k) not in (None, '') for k in ('chrom', 'start', 'end'))
        if coordinate:
            assemblies.add(obs.get('assembly') or args.get('observed_assembly'))
            key = (obs['chrom'], int(obs['start']), int(obs['end']))
            candidates = by_coord.get(key, ())
            if not sequence_id and len(candidates) == 1:
                sequence_id = candidates[0]
            if sequence_id not in candidates:
                raise ValueError('Observed sequence ID and genomic coordinates do not identify the same window')
        group = obs['condition']
        pair = (sequence_id, group)
        if (pair in pairs or sequence_id not in row_positions or group not in group_positions
                or obs['measurement'] != measurement or not obs['provenance'].strip()):
            raise ValueError('Observations require unique matched sequence/group pairs and compatible accessibility semantics')
        i, j = row_positions[sequence_id], group_positions[group]
        wanted = rows[i]['sequence_sha256']
        supplied = obs.get('sequence_sha256')
        if (supplied and supplied != wanted) or (not supplied and not coordinate and not allow_id_only):
            raise ValueError('Supply the exact sequence digest or the matching genomic coordinates and assembly')
        observed = float(obs['value'])
        if not np.isfinite(observed):
            raise ValueError('Observed accessibility values must be finite')
        pairs.add(pair)
        interval = rows[i].get('interval', {})
        matched.append(dict(sequence_id=sequence_id, sequence_sha256=wanted, condition=group,
                            observed=observed, predicted=float(values[i, j]), provenance=obs['provenance'],
                            peak_set=obs.get('peak_set') or 'unspecified',
                            chrom=interval.get('chrom',''), start=interval.get('start'),
                            end=interval.get('end'), strand=interval.get('strand','')))
    if not matched:
        raise ValueError('No compatible sequence/group observations matched')
    if assemblies and (not query or not assembly_labels_match(assemblies | {query['assembly']})):
        raise ValueError('Observed interval assembly must match the queried DNA assembly')
    matched = pd.DataFrame.from_records(matched)
    result = []
    evaluations = [('all', matched)]
    if set(matched['peak_set']) != {'unspecified'}:
        evaluations.extend(matched.groupby('peak_set', sort=False))
    metrics = []
    for peak_set, frame in evaluations:
        per_group = [dict(group=label, **_axis_stat(data)) for label, data in frame.groupby('condition', sort=False)]
        per_peak = [dict(sequence_id=label, **_axis_stat(data)) for label, data in frame.groupby('sequence_id', sort=False)]
        summary = dict(peak_set=peak_set, global_pcc=_global_stat(frame),
                       group_pcc=_distribution(per_group), peak_pcc=_distribution(per_peak))
        metrics.append(summary)
        result.append(dict(summary, per_group=per_group, per_peak=per_peak))
    details = dict(transform='log1p(1000 * max(x, 0))', n_observations=len(matched), measurements=measurement,
                   density_plot='Native log1p(max(x,0)), positive observed points only, KDE fit sample up to 5000',
                   evaluations=result)
    shared.write(stage / 'epizoo-metrics.json', details)
    matched.to_csv(stage / 'matched-accessibility.tsv', index=False, sep='\t')
    if args.get('plot', True):
        with optional_plot(stage):
            save_figure(accessibility_figure(matched, result[0]), stage / 'evaluation.png', dpi=140)
    sources = [*parent['files'], *file_pins([parent_path]), pin]
    limitations = 'Only supplied, exactly matched accessibility observations are included. ' \
                  'Undefined PCC remains null. The training holdout is documented by the model split.'
    return dict(n_observations=len(matched), measurement=measurement, metrics=metrics, limitations=limitations), sources, {
        'prediction_manifest_sha256': sha}


def accessibility_figure(matched, overall):
    from matplotlib.figure import Figure
    from matplotlib import pyplot as plt
    from epizoo.visualization.density import plot_density_scatter

    group_stats = overall['per_group']
    peak_stats = overall['per_peak']
    fig = Figure(figsize=(10, 8), layout='constrained')
    scatter, by_group, by_peak = fig.subplots(3, 1, gridspec_kw={'height_ratios': [2, 1, 1]})
    positive = matched['observed'] > 0
    if positive.sum() >= 3:
        # The native API owns its log transform, point selection and KDE.
        try:
            density_figure, _ = plot_density_scatter(matched['predicted'].to_numpy(),
                                                    matched['observed'].to_numpy(), figsize=(3, 3))
        except (ValueError, np.linalg.LinAlgError):
            density_figure = None
        if density_figure is not None:
            density_figure.canvas.draw()
            scatter.imshow(np.asarray(density_figure.canvas.buffer_rgba()))
            plt.close(density_figure)
        else:
            scatter.text(.5, .5, 'Density undefined for these observations', ha='center')
    else:
        scatter.text(.5, .5, 'Too few positive observations for density estimation', ha='center')
    scatter.set_axis_off()
    by_group.bar(range(len(group_stats)), [s['pcc'] if s['pcc'] is not None else np.nan for s in group_stats])
    by_group.set_xticks(range(len(group_stats)), [s['group'] for s in group_stats], rotation=30, ha='right')
    by_group.set_ylabel('Group PCC')
    by_peak.hist([s['pcc'] for s in peak_stats if s['pcc'] is not None], bins=np.linspace(-1, 1, 21))
    by_peak.set(xlabel='Peak PCC', ylabel='Peaks')
    return fig


def prepare_genome(arguments, context, species):
    from dataclasses import replace
    from agent.orchestration.scientific_inputs import ScientificDiagnostic, ScientificInputRequired, parameter_requirements
    from .sequence_reference import genome_choices, qualified_genome_entries

    entries = genome_choices(qualified_genome_entries(), arguments['assembly'], species, arguments.get('genome_resource'))
    if len(entries) > 1:
        requirement, = parameter_requirements(context.tool, ('genome_resource',))
        raise ScientificInputRequired(replace(requirement, choices=tuple(entry['label'] for entry in entries)),
                                      bindings=arguments)
    if not entries:
        raise ScientificDiagnostic('SEQUENCE_REFERENCE_REQUIRED', 'Select a qualified matching genome.')
    return arguments


def prepare_model(arguments, context):
    from agent.orchestration.scientific_inputs import ScientificInputRequired, parameter_requirements

    if arguments.get('weights_path'):
        return arguments, external_metadata(arguments, context)
    if not arguments.get('sequence_model_path') and not arguments.get('sequence_model_resource'):
        from agent.tools._native_process import NativeExecutionError
        try:
            available = shared.library().entries()
        except NativeExecutionError as exc:
            if exc.code != 'NATIVE_EXECUTION_UNAVAILABLE':
                raise
            available = ()
        entries = [entry['label'] for entry in available
                   if entry['kind'] == 'sequence_predictor' and entry['resource']['family'] == 'EpiZooSeq']
        if entries:
            from dataclasses import replace
            requirement, = parameter_requirements(context.tool, ('sequence_model_resource',))
            raise ScientificInputRequired(replace(requirement, choices=tuple(entries)))
        arguments = context.accepted_input('sequence_model', arguments)
    return arguments, None


def prepare_prediction(arguments, context):
    arguments, _ = prepare_model(arguments, context)
    return prepare_dna(arguments, context)


def prepare_dna(arguments, context):
    from agent.orchestration.scientific_inputs import ScientificInputRequired, parameter_requirements
    if arguments.get('region'):
        if not arguments.get('assembly'):
            raise ScientificInputRequired(*parameter_requirements(context.tool, ('assembly',)))
        return prepare_genome(arguments, context, arguments.get('species'))
    return shared.prepare_sequence_input(arguments, context, epizoo=True)


def prepare_training(arguments, context):
    from dataclasses import replace
    from agent.orchestration.scientific_inputs import ScientificInputRequired, parameter_requirements
    from . import scatac_regulatory_sequences

    source = arguments.get('accessibility_path') or arguments.get('input_path')
    previous = arguments.get('sequence_model_path') or arguments.get('sequence_model_resource')
    if arguments.get('weights_path'):
        previous = external_metadata(arguments, context, training=True)
    if previous and 'max_tokens' not in arguments and 'batch_size' not in arguments and _device(arguments).startswith('cuda'):
        # Only automatic GPU batching depends on the selected predictor's token limit.
        from agent.schemas import StepOutputRef
        if arguments.get('weights_path'):
            model = previous
        elif arguments.get('sequence_model_resource'):
            entry = predictor_entry(shared.library(), previous)
            model = native.bundle_metadata(entry['resource']['bundle']['path'])
        elif isinstance(previous, StepOutputRef):
            model = context.selected[previous.step_id][1]
        else:
            parent = context.existing(previous)
            manifest, _ = shared.load(parent.path, parent.sha256)
            model = manifest['provenance']['model']
        arguments = dict(arguments, max_tokens=model.get('max_tokens', 512))
    if not source:
        raise ScientificInputRequired(*parameter_requirements(context.tool, ('input_path',)))
    if not previous and not arguments.get('input_path') and not arguments.get('embedding_path'):
        return context.accepted_input('embedding', arguments)
    from .cell_representation import dataset_coordinates, representation_resources

    extract = not previous and not arguments.get('embedding_path')
    separate = arguments.get('accessibility_path')
    assembly_key = 'representation_assembly' if separate else 'assembly'
    if separate:
        # Step-wide coordinates belong to input_path. Resolve the peak axis independently.
        if not arguments.get('assembly'):
            target = replace(context, admitted={'scientific_context': context.admitted.get('scientific_context')})
            arguments = dict(arguments, assembly=target.coordinate_context(source).get('assembly'))
        if extract:
            arguments = dataset_coordinates(arguments, context, assembly_key=assembly_key)
    else:
        arguments = context.coordinate_arguments(arguments, source)
    if extract and not arguments.get('representation_trained_model_path'):
        if not arguments.get('species'):
            raise ScientificInputRequired(*parameter_requirements(context.tool, ('species',)), bindings=arguments)
        options = representation_resources(shared.library(), 'epizoo', arguments['species'], arguments.get(assembly_key))
        requested = arguments.get('representation_model_resource_id')
        if requested not in options:
            matches = [entry['id'] for entry in options.values() if requested == entry['label']]
            if len(matches) == 1:
                requested, = matches
            elif requested is None and len(options) == 1:
                requested, = options
            else:
                from agent.orchestration.scientific_inputs import ScientificDiagnostic

                if not options or requested is not None:
                    raise ScientificDiagnostic('EPIZOO_REPRESENTATION_UNAVAILABLE',
                                               'Select an applicable installed EpiZoo representation model.')
                requirement, = parameter_requirements(context.tool, ('representation_model_resource_id',))
                labels = tuple(entry['label'] for entry in options.values())
                raise ScientificInputRequired(replace(requirement, choices=labels), bindings=arguments)
        resource = options[requested]['resource']
        arguments = dict(arguments, representation_model_resource_id=requested, species=resource['species'])
        if separate:
            arguments[assembly_key] = resource['assembly']
    observed = context.existing(source)
    if observed is not None:
        obs, var = scatac_regulatory_sequences._metadata(observed.path)
        if not arguments.get('split_mode') and arguments.get('split_key', 'split') not in var:
            raise ScientificInputRequired(*parameter_requirements(context.tool, ('split_mode',)), bindings=arguments)
        if arguments.get('accessibility_path') is None and not arguments.get('group_key'):
            requirement, = parameter_requirements(context.tool, ('group_key',))
            message = 'Select the observation field that defines the same cells for embeddings and peak counts.'
            choices = tuple(str(key) for key in obs.columns)
            raise ScientificInputRequired(replace(requirement, choices=choices, messages=(message,),
                applicability={**requirement.applicability, 'observed_selection': True, 'field_selection': True}),
                bindings=arguments)
        if arguments.get('group_key') and arguments.get('accessibility_path') is None:
            labels = inputs.labels(obs, arguments['group_key'])
            order = inputs.groups_from(labels, arguments.get('groups'))
            if arguments.get('groups') is None and not previous and len(order) > 1:
                requirement, = parameter_requirements(context.tool, ('groups',))
                multiple = tuple(dict(value=group, label=group) for group in order)
                raise ScientificInputRequired(replace(requirement,
                    applicability={**requirement.applicability, 'multiple_selection': multiple, 'select_all': True},
                    messages=('Select participating groups for both the embedding and peak-count branches.',)),
                    bindings=arguments)
    required = [field for field in ('assembly',) if not arguments.get(field)]
    if (arguments.get('accessibility_path') and not previous
            and not (arguments.get('measurement') or arguments.get('matrix_semantics'))):
        import h5py
        if observed is None:
            required.append('measurement')
        else:
            with h5py.File(observed.path) as source_file:
                if 'uns/matrix_semantics' not in source_file:
                    required.append('measurement')
    if required:
        raise ScientificInputRequired(*parameter_requirements(context.tool, required), bindings=arguments)
    return prepare_genome(arguments, context, arguments.get('sequence_species'))


def training_contract(arguments):
    from agent.orchestration.scientific_inputs import ScientificContract

    return ScientificContract(outputs={'model': {'architecture': 'EpiZooSeq',
                                                   'model_state': 'trained'}},
                              effects={'fixed_group_embeddings': True})
