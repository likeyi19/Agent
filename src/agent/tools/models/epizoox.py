"""Coordinate target-vocabulary EpiZoo sequence transfer, cell tokenization and native training."""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from agent.tools.training_progress import observe_inference, observe_trainer, phase
from .epizoo import MODEL_CONFIG, _add_fixed_loss_buffers, _validate_checkpoint_state_dict
from .scientific_figures import panels, save

OFFICIAL_CHECKPOINT = '6b2d13fdbd54a9b0d56efa5afa81bc4832b813f4eac8662e4d93cc08c9d9b39a'


def target_vocabulary(destination, *, bed=None, matrix=None, assembly=None):
    from epizoo.data.ccre import parse_region
    from agent.tools.data.model_ccre_matrix import _vocabulary
    if bed:
        table, names = _vocabulary(bed)
    elif matrix:
        import h5py
        from anndata.io import read_elem
        from agent.tools.analysis.sequence_reference import coordinates
        with h5py.File(matrix) as handle:
            if assembly and 'uns/assembly' in handle and read_elem(handle['uns/assembly']) != assembly:
                raise ValueError('Selected target genome differs from the matrix assembly.')
            var = read_elem(handle['var'])
        columns = {'chrom', 'start', 'end'} <= set(var)
        rows, _ = coordinates(var, dict(coordinate_source='var_columns' if columns else 'feature_names',
                                        coordinate_system='zero_based_half_open'))
        table = pd.DataFrame(rows)
        names = pd.Index([f'{chrom}:{start}-{end}' for chrom, start, end in rows])
    else:
        raise ValueError('Select a target peak BED or a matrix with genomic features.')
    if names.empty or not names.is_unique:
        raise ValueError('Target vocabulary requires distinct genomic intervals.')
    for region in names:
        parse_region(region)
    table.to_csv(destination, sep='\t', index=False, header=False)
    return names


def sequence_embeddings(names, genome, seam_checkpoint, config, device, batch_size):
    from epizoo.data.ccre import extract_dna_sequences, parse_region
    from epizoo.data.datasets import SEAMDataset, collate_fn_seam
    from epizoo.models.seam import SEAM, SEAMConfig
    from epizoo.inference.embeddings import extract_seq_embeddings
    seam = SEAM(SEAMConfig(str(config)))
    seam.load_state_dict(torch.load(seam_checkpoint, map_location='cpu', mmap=True, weights_only=True))
    values = np.empty((len(names), seam.cfg.emb_dim), dtype=np.float32)
    # Bound the text/tokenizer working set while retaining the complete model vocabulary.
    chunk = max(1024, batch_size)
    for start in range(0, len(names), chunk):
        regions = names[start:start + chunk]
        sequences = extract_dna_sequences(genome, regions, on_error='raise', show_progress=False)
        for region, sequence in zip(regions, sequences, strict=True):
            _, left, right = parse_region(region)
            if len(sequence) != right - left:
                raise ValueError(f'Target interval extends beyond its reference contig: {region}')
        loader = DataLoader(SEAMDataset(sequences, str(config)), batch_size=batch_size,
                            collate_fn=collate_fn_seam, shuffle=False)
        values[start:start+len(regions)] = extract_seq_embeddings(seam, loader, device=device, show_progress=False)
    if not np.isfinite(values).all():
        raise ValueError('SEAM returned nonfinite target embeddings.')
    return values


def retained_vocabulary(reference, species):
    from agent.tools.data.model_ccre_matrix import _vocabulary
    # These are the ordered retained rows distributed with the pretrained branches.
    retained_filters = {'human': '994d9c3e87208074e695c4c418b28d9587dd8991ad033cf33e62f96ceebc7875',
                        'mouse': '96a80287ae085d7e9e10d05f0dd7d5b266ad86d08b91b01ccc07af6b9b01e393'}
    if reference['filter']['sha256'] != retained_filters[species]:
        raise ValueError('Selected filter does not identify the official retained reference branch.')
    retained = pd.read_csv(reference['filter']['path'], usecols=['idx', 'cCRE'])
    _, original = _vocabulary(reference['vocabulary']['path'])
    if (len(retained) != MODEL_CONFIG[species+'_vocab_size'] or not retained.idx.is_unique
            or not retained.idx.is_monotonic_increasing or retained.idx.min() < 0
            or not np.array_equal(original.take(retained.idx), retained.cCRE)):
        raise ValueError('Reference BED and retained pretrained vocabulary disagree.')
    return pd.Index(retained.cCRE), retained.idx.to_numpy()


def write_regions(path, regions):
    from epizoo.data.ccre import parse_region
    with path.open('w') as stream:
        for region in regions:
            print(*parse_region(region), sep='\t', file=stream)


def map_vocabulary(root, names, reference, chain, species):
    regions, _ = retained_vocabulary(reference, species)
    with TemporaryDirectory() as temp:
        bed = Path(temp)/'retained.bed'
        write_regions(bed, regions)
        return map_regions(root, names, regions, bed, chain)


def map_regions(root, names, regions, bed, chain, *, joint_species=None):
    from epizoo.data.ccre import build_ccre_map
    with TemporaryDirectory() as temp:
        def observe(mapping, target_count, reference_count, lifted, overlaps):
            import json
            selected_bp = {}
            with Path(overlaps).open() as stream:
                for line in stream:
                    fields = line.split()
                    target, reference, bp = int(fields[3]), fields[7], int(fields[8])
                    if bp and mapping.get(target) == int(reference):
                        selected_bp[target] = max(selected_bp.get(target, 0), bp)
            with Path(lifted).open() as stream:
                lifted_count = len({line.split()[3] for line in stream if line.strip()})
            values = list(selected_bp.values())
            evidence = dict(lifted_targets=lifted_count, retained_reference_features=reference_count,
                mapped_targets=len(mapping), target_features=target_count,
                selected_overlap_bp_median=float(np.median(values)) if values else None,
                selected_overlap_bp_total=sum(values))
            (root/'mapping-overlap.json').write_text(json.dumps(evidence))
        from agent.tools.data.liftover_chain import native_chain_path
        mapping = build_ccre_map(str(root/'vocabulary.bed'), str(bed), native_chain_path(chain, temp), evidence_callback=observe)
    rows = [(i, names[i], j, regions[j]) for i,j in sorted(mapping.items())]
    pd.DataFrame(rows, columns=['target_index','target_region','reference_index','reference_region']).to_csv(
        root/'mapping.tsv', sep='\t', index=False)
    if joint_species:
        import json
        overlap = json.loads((root/'mapping-overlap.json').read_text())
        joint_mapping_figure(root, len(regions), overlap, len(set(mapping.values())), *joint_species)
        return mapping
    fig, (ax,) = panels()
    ax.bar(['Mapped', 'Unmapped'], [len(rows), len(names)-len(rows)])
    ax.set_ylabel('Target intervals')
    save(fig, root, 'mapping.png')
    return mapping


def joint_mapping_figure(root, anchor_total, overlap, shared, anchor_name, partner_name):
    total = overlap['target_features']
    mapped = overlap['mapped_targets']
    fig, (coverage, vocabulary) = panels(2, width=4.3, height=3.5)
    fig.suptitle(f'{partner_name} → {anchor_name}  ·  joint vocabulary')
    coverage.set_title(f'Partner mapping  ·  {mapped/total:.1%} mapped')
    vocabulary.set_title(f'{anchor_total+total-mapped:,} unique joint tokens')
    for ax, names, counts, colors in (
        (coverage, ('Input', 'Lifted', 'Mapped'), (total, overlap['lifted_targets'], mapped),
         ('#576977','#6b9ab0','#277d83')),
        (vocabulary, ('Shared', 'Anchor only', 'Partner only'), (shared, anchor_total-shared, total-mapped),
         ('#277d83','#50669a','#c87b39'))):
        bars = ax.barh(names, counts, color=colors)
        ax.invert_yaxis()
        ax.bar_label(bars, labels=[f'{v:,}' for v in counts], padding=4, fontsize=9)
        ax.margins(x=.35)
        ax.spines[['top','right']].set_visible(False)
    coverage.set_xlabel('Partner cCREs')
    vocabulary.set_xlabel('Joint tokens')
    vocabulary.ticklabel_format(style='plain', axis='x')
    save(fig, root, 'mapping.png')


def initialize(checkpoint, sequences, strategy, mapping, reference_species):
    from epizoo.models.epizoo_x import EpiZooX, EpiZooXConfig
    from epizoo.models.transfer import transfer_epizoox_state_dict, transfer_epizoox_state_dict_with_map
    source = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=True)
    _validate_checkpoint_state_dict(source)
    config = EpiZooXConfig(vocab_size=len(sequences)+4,
                            **{k:v for k,v in MODEL_CONFIG.items() if k in EpiZooXConfig.__dataclass_fields__ and k != 'vocab_size'})
    if strategy == 'mapped':
        state = transfer_epizoox_state_dict_with_map(source, sequences, mapping, source_species=reference_species)
    elif strategy == 'de_novo' and mapping is None:
        state = transfer_epizoox_state_dict(source, sequences)
    else:
        raise ValueError('Select mapped or de novo transfer.')
    _add_fixed_loss_buffers(state, config)
    with torch.device('meta'):
        model = EpiZooX(config)
    model.load_state_dict(state, assign=True, strict=True)
    return model.float()


def reload(checkpoint, config):
    from epizoo.models.epizoo_x import EpiZooX, EpiZooXConfig
    with torch.device('meta'):
        model = EpiZooX(EpiZooXConfig(**config))
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=True),
                          strict=True, assign=True)
    return model


def sentences(data, df=None, corpus_cells=None, *, retained_indices=None):
    from epizoo.data.processing import compute_document_frequency, compute_tfidf, generate_cell_sentences
    if df is None:
        df = compute_document_frequency(data.X)
        corpus_cells = data.n_obs
    prepared = compute_tfidf(data, df=df, cell_number=corpus_cells, verbose=False)
    if retained_indices is not None:
        from epizoo.data.processing import filter_cCREs
        prepared = filter_cCREs(prepared, retained_indices, species=None, verbose=False)
    ranked = generate_cell_sentences(prepared)
    return ranked.obs['cell_indices'].tolist(), df, corpus_cells


def embed(model, ranked, *, mapped_indices, device, max_length, batch_size, joint=None):
    from epizoo.data.datasets import InferenceCellDatasetX, inference_collate_fn_x
    from epizoo.inference.embeddings import extract_cell_embeddings
    if mapped_indices is not None:
        if not len(mapped_indices):
            raise ValueError('Post-train this model before embedding cells. Its initialization inherited zero target identity rows.')
        tokens = {int(i) + 4 for i in mapped_indices}
        ranked = [[token for token in row if token in tokens] for row in ranked]
    sizes = np.array([len(row) for row in ranked])
    if joint is None:
        dataset = InferenceCellDatasetX(ranked, max_length=max_length)
    else:
        from epizoo.data.datasets import InferenceCellDatasetJoint
        dataset = InferenceCellDatasetJoint(ranked, max_length=max_length, **joint)
    loader = DataLoader(dataset, batch_size=batch_size,
                        collate_fn=inference_collate_fn_x, shuffle=False)
    values = extract_cell_embeddings(model, observe_inference(loader, phase='embedding_inference'),
                                     device=device, show_progress=False)
    if values.shape != (len(ranked), model.cfg.emb_dim) or not np.isfinite(values).all():
        raise ValueError('Invalid EpiZooX embedding shape or values.')
    return values, sizes


def train(model, ranked, root, options, *, joint=None):
    from epizoo.data.datasets import CellDatasetX, collate_fn_x
    from epizoo.train.posttrain import EpiZooXPostTrainer, EpiZooXPostTrainConfig
    settings = dict(max_length=options['max_length'], cca_alpha=options['cca_alpha'])
    if joint is None:
        dataset = CellDatasetX(ranked, num_ccres=model.cfg.signal_vocab_size, **settings)
    else:
        from epizoo.data.datasets import CellDatasetJoint
        dataset = CellDatasetJoint(ranked, **joint, **settings)
    loader = DataLoader(dataset, batch_size=options['batch_size'], shuffle=True, collate_fn=collate_fn_x)
    steps = options['steps']
    warmup = options['warmup_steps']
    config = EpiZooXPostTrainConfig(mode='sr_cca', max_steps=steps, lr=options['learning_rate'],
        warmup_steps=steps//5 if warmup is None else warmup, freeze_seq_emb=True, device=options['device'],
        log_steps=1, save_steps=steps+1, output_dir=str(root), log_file='loss.csv')
    trainer = EpiZooXPostTrainer(model, loader, config)
    observe_trainer(trainer)
    trainer.train()
    phase('saving_checkpoint')
    history = pd.read_csv(root/'loss.csv')
    training_figure(root, history, trainer.optimizer_updates, trainer.global_step)
    return dict(native_config=asdict(config), requested_iterations=steps, executed_iterations=trainer.global_step,
                optimizer_updates=trainer.optimizer_updates, amp_skipped_updates=trainer.global_step-trainer.optimizer_updates,
                batch_size=options['batch_size'], max_length=options['max_length'], cca_alpha=options['cca_alpha'])


def training_figure(root, history, updates, iterations, *, title='EpiZooX post-training'):
    from matplotlib.ticker import MaxNLocator
    fig, (ax,) = panels()
    for key,label,color in (('loss','Total','#243746'),('sr_loss','Signal reconstruction','#cb7036'),
                            ('cca_loss','CCA','#287a82')):
        ax.plot(history.global_step, history[key], marker='o' if iterations<20 else None,
                markersize=4, label=label, color=color)
    ax.set(title=f'{title}  ·  {updates:,}/{iterations:,} updates applied',
           xlabel='Completed training iteration', ylabel='Native loss')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False)
    save(fig, root, 'training.png')


def initialize_joint(root, anchor_regions, partner_regions, mapping, checkpoint, sequences, branch, architecture):
    from epizoo.data.ccre import build_joint_ccre_maps, get_joint_ccre_count
    from epizoo.models.epizoo_x import EpiZooX, EpiZooXConfig
    from epizoo.models.transfer import transfer_epizoox_joint_state_dict
    anchors, partners = build_joint_ccre_maps(len(anchor_regions), len(partner_regions), mapping)
    count = get_joint_ccre_count(anchors, partners)
    shared = {partners[i] for i in mapping}
    members = []
    for role, regions, tokens in [('anchor', anchor_regions, anchors), ('partner', partner_regions, partners)]:
        members.append(pd.DataFrame(dict(role=role, original_index=np.arange(len(regions)), region=regions,
            joint_token=[tokens[i] for i in range(len(regions))])))
    table = pd.concat(members, ignore_index=True).sort_values('joint_token', kind='stable')
    table['category'] = np.where(table.joint_token.isin(shared), 'shared', table.role + '_specific')
    table.to_csv(root/'joint-members.tsv.gz', sep='\t', index=False)
    source = torch.load(checkpoint, mmap=True, weights_only=True, map_location='cpu')
    if branch:
        _validate_checkpoint_state_dict(source)
    config = {k:v for k,v in architecture.items() if k in EpiZooXConfig.__dataclass_fields__}
    config['vocab_size'] = count + 4
    cfg = EpiZooXConfig(**config)
    state = transfer_epizoox_joint_state_dict(source, sequences, anchors, partners, source_species=branch)
    _add_fixed_loss_buffers(state, cfg)
    with torch.device('meta'):
        model = EpiZooX(cfg)
    model.load_state_dict(state, strict=True, assign=True)
    return model.float()
