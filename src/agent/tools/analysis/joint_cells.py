"""Species-local preparation for native joint EpiZooX datasets."""
from pathlib import Path
import shutil

import anndata as ad
import numpy as np
import pandas as pd

from agent.tools._file_identity import pins as file_pins, snapshots
from agent.tools.data.authority_context import current
from agent.tools.data.model_ccre_matrix import measured_input
from agent.tools.models import epizoox
from agent.tools.training_progress import phase
from .species_model import POSTTRAIN

VOCABULARY_FILES = ('anchor.bed', 'vocabulary.bed', 'mapping.tsv', 'joint-members.tsv.gz', 'mapping-overlap.json')
OFFICIAL_FILES = ('anchor-filter.npy', 'anchor-input.bed')


def _paths(value):
    if not value:
        return []
    return list(value) if isinstance(value, (tuple,list)) else [value]


def dataset_scope(path, checksum):
    from .peak_h5ad import dataset_species
    from .sequence_reference import assembly_observations
    species = dataset_species(path)
    scope = {} if species is None else {'species': species}
    rows = assembly_observations(path, checksum)['observations']
    assemblies = {value for row in rows for value in row['values']}
    if len(assemblies) == 1 and any(row['complete'] for row in rows):
        scope['assembly'] = assemblies.pop()
    return scope


def compatible_roles(record, selected_role, *claims):
    from agent.tools.data.scatac_reference import species_match
    def matches(left, right):
        if left.get('assembly') and right.get('assembly') and left['assembly'] != right['assembly']:
            return False
        return not left.get('species') or not right.get('species') or species_match(left['species'], right['species'])

    dataset = {}
    for claim in claims:
        if not matches(claim, dataset):
            raise ValueError('The dataset species or genome assembly conflicts with its declarations.')
        dataset.update({k:claim[k] for k in ('species', 'assembly') if claim.get(k)})
    roles = []
    for role in ('anchor', 'partner'):
        identity = record[role]
        scope = dict(species=identity.get('identity') or identity.get('species'), assembly=identity.get('assembly'))
        if (not selected_role or role == selected_role) and matches(scope, dataset):
            roles.append(role)
    if not roles:
        raise ValueError('The dataset species or genome assembly conflicts with the selected joint model role.')
    return roles


def check_member_axis(members, role, names):
    rows = members.loc[members.role == role].set_index('original_index')
    if (not rows.index.is_unique or len(rows) != len(names)
            or not np.array_equal(rows.region.reindex(range(len(names))).to_numpy(), names)):
        raise ValueError('Joint membership differs from the ordered ' + role + ' vocabulary.')


def apply_model(tool, root, record, pins, opts, sources, digests, *, embedding_source=None, original=None, count_slot='X'):
    from epizoo.data.processing import compute_document_frequency
    from .peak_h5ad import scientific_properties
    training = tool == POSTTRAIN
    if not training and record.get('model_state') == 'initialized':
        raise ValueError('Post-train the joint EpiZooX before extracting cell embeddings.')
    if training and not opts.get('partner_input_path'):
        raise ValueError('Provide anchor and partner populations for joint post-training.')
    primary = str(opts['input_path'])
    primary_sha = (embedding_source or file_pins([primary])[0])['sha256']
    primary_scope = dataset_scope(primary, primary_sha)
    choices = compatible_roles(record, 'anchor' if training else opts.get('dataset_role'), primary_scope, opts)
    if len(choices) != 1:
        raise ValueError('Identify the participating species or assembly of the input cells.')
    role, = choices
    populations = {role:[(opts['input_path'], opts.get('matrix_semantics'))]}
    populations[role].extend((p,opts.get('additional_matrix_semantics')) for p in _paths(opts.get('additional_input_path')))
    if opts.get('partner_input_path'):
        populations['partner'] = [(p, opts.get('partner_matrix_semantics')) for p in _paths(opts['partner_input_path'])]
    paths = [str(p) for group in populations.values() for p,_ in group]
    if len(paths) != len(set(paths)):
        raise ValueError('A dataset was selected more than once.')
    required = {'model.pth', 'config.json', 'joint-members.tsv.gz'}
    if training:
        required.update(VOCABULARY_FILES, OFFICIAL_FILES)
    elif role == 'anchor' and 'anchor-input.bed' in pins:
        required.update(OFFICIAL_FILES)
    else:
        required.add('anchor.bed' if role == 'anchor' else 'vocabulary.bed')
    if not opts.get('recompute_df'):
        required.update(name+'-df.npy' for name in populations)
    digests.update((f['path'], f['sha256']) for name, f in pins.items() if name in required)
    sources.update(digests)
    sources.update(paths)
    before = snapshots(sources)
    from .model_inputs import compressed_table
    columns = ['role','original_index','joint_token']
    if opts.get('weights_path'):
        columns.append('region')
    members = compressed_table(pins['joint-members.tsv.gz']['path'], sep='\t', usecols=columns)
    maps = {key:group.set_index('original_index').joint_token.to_dict() for key,group in members.groupby('role')}
    sentences, roles, metadata, datasets = [], [], [], []
    for role, group in populations.items():
        species = record[role]
        vocab = ('anchor-input.bed' if 'anchor-input.bed' in pins else 'anchor.bed') if role=='anchor' else 'vocabulary.bed'
        retained = np.load(pins['anchor-filter.npy']['path']) if vocab=='anchor-input.bed' else None
        df_name = role+'-df.npy'
        inherited = df_name in pins and not opts.get('recompute_df')
        df = np.load(pins[df_name]['path']) if inherited else None
        corpus = species['df_corpus_cells'] if inherited else 0
        matrices = []
        for path, measurement in group:
            path = str(path)
            checksum = primary_sha if path == primary else file_pins([path])[0]['sha256']
            scope = primary_scope if path == primary else dataset_scope(path, checksum)
            if path != primary:
                compatible_roles(record, role, scope)
            observed = measurement if original is not None else scientific_properties(path, ('measurement.X',)).get('measurement.X')
            if observed == 'unspecified_retained_measurement':
                observed = None
            declaration = measurement if path == primary else observed or measurement
            digests[path] = checksum
            data, route, origin, origin_sha = measured_input(path,checksum,pins[vocab],context=current(),
                assembly=species['assembly'],reference_assembly=species['assembly'],declared_measurement=declaration,
                original=original, count_slot=count_slot)
            if opts.get('weights_path') and not matrices:
                names = data.var_names if retained is None else data.var_names[retained]
                check_member_axis(members, role, names)
            if origin not in sources:
                sources.add(origin)
                before.update(snapshots([origin]))
            digests[origin] = origin_sha
            if not data.n_obs:
                raise ValueError('The selected population is empty.')
            if not inherited:
                counts = compute_document_frequency(data.X)
                if df is None:
                    df = counts
                else:
                    df += counts
                corpus += data.n_obs
            matrices.append(data)
            datasets.append(dict(role=role, source_sha256=checksum, source_path=path, cells=data.n_obs,
                                 species=species['species'], assembly=species['assembly'], source_coordinates=scope,
                                 preparation=route, matrix_semantics='fragment_counts' if route == 'fragment_overlap_counts'
                                 else observed or declaration, measurement_source_sha256=origin_sha))
            if not training:
                metadata.append(data.obs)
        for data in matrices:
            ranked, _, _ = epizoox.sentences(data, df, corpus, retained_indices=retained)
            sentences.extend(ranked)
            roles.extend(['ref' if role=='anchor' else 'new'] * len(ranked))
        if training:
            np.save(root/df_name, df)
            species.update(df_corpus_cells=corpus, df_source='inherited' if inherited else 'current_data')
    joint = dict(species=roles, ref_to_joint=maps['anchor'], new_to_joint=maps['partner'])
    phase('loading_model')
    model = epizoox.reload(pins['model.pth']['path'],record['architecture'])
    provenance = dict(vocabulary_kind='joint',
                      species=', '.join(record[r]['species'] for r in populations), datasets=datasets)
    if opts.get('trained_model_sha256'):
        provenance['parent_manifest_sha256'] = opts['trained_model_sha256']
    else:
        provenance.update(joint_members_sha256=pins['joint-members.tsv.gz']['sha256'], model_source='external',
                          model_state=record.get('model_state','unknown'))
    if training:
        for name in (*VOCABULARY_FILES, *OFFICIAL_FILES):
            if name in pins:
                shutil.copyfile(pins[name]['path'], root/name)
        record.update(epizoox.train(model, sentences, root, opts, joint=joint))
        if record['optimizer_updates']:
            record['model_state'] = 'posttrained'
        record.update(seed=opts['seed'], parent_manifest_sha256=opts['trained_model_sha256'])
    else:
        values, sizes = epizoox.embed(model, sentences, mapped_indices=None, joint=joint,
            device=opts['device'], batch_size=opts['batch_size'], max_length=opts['max_length'])
        phase('saving_result')
        role, = populations
        source, = datasets
        provenance.update(embedding_dim=values.shape[1], n_features=model.cfg.signal_vocab_size, dataset_role=role,
            token_selection='joint_vocabulary', species=record[role]['species'], assembly=record[role]['assembly'],
            source_sha256=source['source_sha256'], checkpoint_sha256=pins['model.pth']['sha256'],
            df_source='inherited' if inherited else 'current_data', df_corpus_cells=corpus,
            cells_without_informative_tokens=int((sizes==0).sum()))
        if inherited:
            provenance['df_sha256'] = pins[df_name]['sha256']
        embedded = ad.AnnData(obs=metadata[0], obsm={'X_epizoo':values},
            uns={'representation':{k:v for k,v in provenance.items() if k!='datasets'}})
    return model if training else embedded, len(sentences), provenance, before
