"""Species-local preparation for native joint EpiZooX datasets."""
from pathlib import Path
import json
import shutil

import anndata as ad
from anndata.io import read_elem
import h5py
import numpy as np
import pandas as pd

from agent.tools._file_identity import file_closure, snapshots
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
    from .peak_h5ad import inspect, metadata_item
    from .sequence_reference import assembly_observations
    from agent.tools.data.scatac_reference import canonical_species
    scope = {}
    with h5py.File(path) as handle:
        item = metadata_item(handle, 'uns/species')
        if isinstance(item, h5py.Dataset) and item.shape == () and item.dtype.kind in ('O','S','i','u'):
            inspect(handle, require_matrix=False, metadata_paths=('uns/species',), max_logical_bytes=4096)
            value = int(item[()]) if item.dtype.kind in ('i','u') else item.asstr()[()]
            if isinstance(value, str) and value.startswith('{'):
                try:
                    value = json.loads(value)
                except ValueError:
                    value = None
            if isinstance(value, (int, str)) or canonical_species(value):
                scope['species'] = value
        elif isinstance(item, h5py.Group):
            # AnnData can encode the same qualified species descriptor as a mapping.
            paths = ('uns/species/scientific_name', 'uns/species/taxonomy_id')
            if all(isinstance(metadata_item(handle, p), h5py.Dataset) and handle[p].ndim == 0 for p in paths):
                inspect(handle, require_matrix=False, metadata_paths=paths, max_logical_bytes=4096)
                value = dict(scientific_name=read_elem(handle[paths[0]]), taxonomy_id=read_elem(handle[paths[1]]))
                if isinstance(value['taxonomy_id'], (int, np.integer)):
                    value['taxonomy_id'] = int(value['taxonomy_id'])
                    if canonical_species(value):
                        scope['species'] = value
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


def apply_model(tool, root, record, pins, opts, sources, digests):
    from epizoo.data.processing import compute_document_frequency
    from .peak_h5ad import scientific_properties
    training = tool == POSTTRAIN
    if not training and record['model_state'] != 'posttrained':
        raise ValueError('Post-train the joint EpiZooX before extracting cell embeddings.')
    if training and not opts.get('partner_input_path'):
        raise ValueError('Provide anchor and partner populations for joint post-training.')
    primary = str(opts['input_path'])
    primary_sha = file_closure([primary])[0]['sha256']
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
    sources.update(paths)
    before = snapshots(sources)
    members = pd.read_csv(pins['joint-members.tsv.gz']['path'], sep='\t', usecols=['role','original_index','joint_token'])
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
            checksum = primary_sha if path == primary else file_closure([path])[0]['sha256']
            scope = primary_scope if path == primary else dataset_scope(path, checksum)
            if path != primary:
                compatible_roles(record, role, scope)
            observed = scientific_properties(path, ('measurement.X',)).get('measurement.X')
            if observed == 'unspecified_retained_measurement':
                observed = None
            declaration = measurement if path == primary else observed or measurement
            digests[path] = checksum
            data, route, origin, origin_sha = measured_input(path,checksum,pins[vocab],context=current(),
                assembly=species['assembly'],reference_assembly=species['assembly'],declared_measurement=declaration)
            if origin not in sources:
                sources.add(origin)
                before.update(snapshots([origin]))
            digests[origin] = origin_sha
            if not data.n_obs:
                raise ValueError('The selected population is empty.')
            if not inherited:
                counts = compute_document_frequency(data.X)
                df = counts if df is None else df + counts
                corpus += data.n_obs
            matrices.append(data)
            datasets.append(dict(role=role, source_sha256=checksum, source_path=path, cells=data.n_obs,
                                 species=species['species'], assembly=species['assembly'], source_coordinates=scope,
                                 preparation=route, matrix_semantics='fragment_counts' if route == 'fragment_overlap_counts'
                                 else observed or declaration, measurement_source_sha256=origin_sha))
            if not training:
                with h5py.File(path) as handle:
                    obs = read_elem(handle['obs'])
                if not obs.index.equals(data.obs_names):
                    raise ValueError('Prepared cells differ from the selected population.')
                metadata.append(obs)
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
    provenance = dict(parent_manifest_sha256=opts['trained_model_sha256'], vocabulary_kind='joint',
                      species=', '.join(record[r]['species'] for r in populations), datasets=datasets)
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
        provenance.update(embedding_dim=values.shape[1], n_features=record['n_features'], dataset_role=role,
            token_selection='joint_vocabulary', species=record[role]['species'], assembly=record[role]['assembly'],
            source_sha256=source['source_sha256'], checkpoint_sha256=pins['model.pth']['sha256'],
            df_sha256=pins[role+'-df.npy']['sha256'], df_corpus_cells=record[role]['df_corpus_cells'],
            cells_without_informative_tokens=int((sizes==0).sum()))
        ad.AnnData(obs=metadata[0], obsm={'X_epizoo':values},
            uns={'representation':{k:v for k,v in provenance.items() if k!='datasets'}}).write_h5ad(root/'embedding.h5ad')
    return model, len(sentences), provenance, before
