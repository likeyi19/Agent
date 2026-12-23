"""Pinned native EpiZooSeq objects and a portable checkpoint bundle."""
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile, is_zipfile
import json

from agent.tools._file_identity import pins

CONFIG_FILES = (
    'config.json', 'tokenizer.json', 'tokenizer_config.json',
    'configuration_bert.py', 'bert_layers.py', 'bert_padding.py', 'flash_attn_triton.py',
)
BUNDLE_SCHEMA = 'epizoo-sequence-model.v1'


def config_directory():
    import epizoo

    return Path(epizoo.__file__).resolve().parents[1] / 'config' / 'SEAM_config'


def config_identity(directory):
    return {Path(pin['path']).name: pin['sha256']
            for pin in pins(directory / name for name in CONFIG_FILES)}


def bundle_metadata(path, *, optional=False, config=None):
    if optional and not is_zipfile(path):
        return None
    with ZipFile(path) as bundle:
        if optional and 'model.json' not in bundle.NameToInfo:
            return None
        members = {'model.json', 'checkpoint.pth', 'group-embeddings.npy',
                   *('SEAM_config/' + name for name in CONFIG_FILES)}
        if set(bundle.namelist()) != members or len(bundle.infolist()) != len(members):
            raise ValueError('Supply a complete EpiZooSeq bundle with weights, ordered embeddings and configuration')
        if bundle.getinfo('model.json').file_size > 1024**2:
            raise ValueError('EpiZooSeq model configuration exceeds the metadata bound')
        metadata = json.loads(bundle.read('model.json'))
    groups = metadata['groups']
    if (metadata['schema'] != BUNDLE_SCHEMA or not groups or len(set(groups)) != len(groups)
            or any(not isinstance(group, str) or not group for group in groups)
            or not metadata['measurement'] or type(metadata['max_tokens']) is not int
            or metadata['max_tokens'] < 2):
        raise ValueError('Invalid ordered groups or measurement in the EpiZooSeq model bundle')
    if config:
        for key, value in metadata['architecture'].items():
            if config['architecture'].get(key, value) != value:
                raise ValueError('Supplied architecture differs from the selected EpiZooSeq bundle.')
        for key in ('groups', 'measurement', 'cell_context_species', 'max_tokens'):
            if key in config and config[key] != metadata[key]:
                raise ValueError('Supplied model settings differ from the selected EpiZooSeq bundle.')
    return metadata


def _assign(model, state):
    # The pinned native SEAM builds a CPU ALiBi tensor and non-persistent buffers.
    # Keep constructor initialization (including RNG for a fresh prediction head).
    dtype = next(model.parameters()).dtype
    model.load_state_dict(state, assign=True)
    return model.to(dtype=dtype)


def load_seam(checkpoint, config=None):
    from epizoo.models.seam import SEAM, SEAMConfig
    from .weights import native_config, state_dict

    state = state_dict(checkpoint)
    options = dict(config or {}, cfg_path=str(config_directory()))
    options.setdefault('emb_dim', state['proj.weight'].shape[0])
    model = SEAM(native_config(SEAMConfig, options))
    return _assign(model, state)


def build_model(embeddings, architecture, *, checkpoint=None, seam=None):
    import numpy as np
    from .weights import state_dict
    from epizoo.models.epizoo_seq import EpiZooSeq, EpiZooSeqConfig

    if (checkpoint is not None) == (seam is not None):
        raise ValueError('Select pretrained SEAM for initialization or complete EpiZooSeq weights')
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.ndim != 2 or not min(embeddings.shape) or not np.isfinite(embeddings).all():
        raise ValueError('Cell-group embeddings must be a finite, nonempty two-dimensional matrix')
    state = state_dict(checkpoint or seam)
    options = {k:architecture[k] for k in ('seq_emb_dim','hidden_dim','dropout','trust_remote_code') if k in architecture}
    if seam is not None and 'proj.weight' in state:
        options.setdefault('seq_emb_dim', state['proj.weight'].shape[0])
    if checkpoint is not None and 'head.0.weight' in state:
        width, inputs = state['head.0.weight'].shape
        options.setdefault('hidden_dim',width)
        options.setdefault('seq_emb_dim',inputs-embeddings.shape[1])
    cfg = EpiZooSeqConfig(cfg_path=str(config_directory()), **options)
    model = EpiZooSeq(embeddings, cfg)
    receiver = model if checkpoint is not None else model.seam
    _assign(receiver, state)
    return model


def load_bundle(path, metadata):
    import hashlib
    import numpy as np

    identity = config_identity(config_directory())
    if metadata['tokenizer'] != identity:
        raise ValueError('This model requires the matching pinned SEAM configuration and tokenizer')
    with ZipFile(path) as bundle:
        for name, sha in identity.items():
            if hashlib.sha256(bundle.read('SEAM_config/' + name)).hexdigest() != sha:
                raise ValueError('Bundled SEAM configuration differs from the declared identity')
        with bundle.open('group-embeddings.npy') as stream:
            embeddings = np.load(stream, allow_pickle=False)
        if len(embeddings) != len(metadata['groups']):
            raise ValueError('Fixed embedding rows differ from the model group axis')
        with bundle.open('checkpoint.pth') as source:
            return build_model(embeddings, metadata['architecture'], checkpoint=source)


def save_bundle(path, model, checkpoint, groups, measurement, species, max_tokens):
    architecture = asdict(model.cfg)
    architecture.pop('cfg_path')
    return write_bundle(path, checkpoint, model.cell_type_emb.detach().cpu().numpy(),
                        groups=groups, measurement=measurement, species=species,
                        max_tokens=max_tokens, architecture=architecture)


def write_bundle(path, checkpoint, group_embeddings, *, groups, measurement, species,
                 max_tokens=512, architecture=None):
    import numpy as np

    matrix = np.asarray(group_embeddings)
    if (matrix.ndim != 2 or min(matrix.shape) < 1 or not np.issubdtype(matrix.dtype, np.number)
            or not np.isfinite(matrix).all() or len(matrix) != len(groups)):
        raise ValueError('Provide one finite embedding row per ordered group')
    directory = config_directory()
    architecture = {} if architecture is None else dict(architecture)
    if set(architecture) - {'seq_emb_dim','hidden_dim','dropout','trust_remote_code'}:
        raise ValueError('Supply the native EpiZooSeq architecture parameters')
    groups = list(groups)
    if (not groups or any(type(group) is not str or not group for group in groups)
            or len(set(groups)) != len(groups) or not measurement or type(max_tokens) is not int or max_tokens < 2):
        raise ValueError('EpiZooSeq bundles require exact ordered group names, measurement and token limit')
    metadata = dict(schema=BUNDLE_SCHEMA, architecture=architecture, groups=groups,
                    measurement=measurement, cell_context_species=species, max_tokens=max_tokens,
                    tokenizer=config_identity(directory))
    with ZipFile(path, 'x') as bundle:
        bundle.writestr('model.json', json.dumps(metadata, ensure_ascii=False, allow_nan=False))
        with bundle.open('group-embeddings.npy', 'w', force_zip64=True) as stream:
            np.save(stream, matrix, allow_pickle=False)
        bundle.write(checkpoint, 'checkpoint.pth')
        for name in CONFIG_FILES:
            bundle.write(directory / name, 'SEAM_config/' + name)
    return metadata


def loader(sequences, *, targets=None, max_tokens=512, batch_size, shuffle=False, seed=0):
    import torch
    from torch.utils.data import DataLoader
    from epizoo.data.datasets import SEAMDataset, collate_fn_seam

    dataset = SEAMDataset(sequences, cfg_path=str(config_directory()),
                          signals=targets, max_length=max_tokens)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed), collate_fn=collate_fn_seam)
