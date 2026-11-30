"""Typed construction for direct upstream representation-learning calls."""
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader


def training_dataset_dimensions():
    from inspect import signature
    from epizoo.data.datasets import CellDataset
    from agent.tools.models.epizoo import MODEL_CONFIG

    defaults = signature(CellDataset).parameters
    return dict(dataset_defaults={key: defaults[key].default for key in ('human_num_ccres', 'mouse_num_ccres')},
                model_dimensions={species + '_num_ccres': MODEL_CONFIG[species + '_vocab_size']
                                  for species in ('human', 'mouse')})


def build_model(package, checkpoint, *, config=None, lora=None, device='cpu'):
    from agent.tools.models import epiagent, epizoo
    if package == 'epiagent':
        if config or lora:
            raise ValueError('Human EpiAgent uses its pretrained UFE architecture')
        return epiagent.load_model(checkpoint, device)
    if lora is None:
        return epizoo.load_model(checkpoint, device=device)
    from epizoo.train.finetune import LoRAConfig
    return epizoo.load_trained_model(checkpoint, config, LoRAConfig(**lora), device)


def build_loader(data, *, package, dataset, sentence_key, species=None, dataset_kwargs=None, batch_size=1,
                 shuffle=False, drop_last=False):
    from epiagent import dataset as human
    from epizoo.data import datasets as joint
    choices = {'epiagent': {'CellDataset': (human.CellDataset,human.collate_fn),
                            'CellDatasetForUFE': (human.CellDatasetForUFE,human.collate_fn_for_UFE)},
               'epizoo': {'InferenceCellDataset': (joint.InferenceCellDataset,joint.inference_collate_fn),
                          'CellDataset': (joint.CellDataset,joint.collate_fn)}}
    factory, collate = choices[package][dataset]
    args = dict(dataset_kwargs or {}, cell_sentences=data.obs[sentence_key].tolist())
    if dataset == 'CellDatasetForUFE':
        args['adata'] = data
    if package == 'epizoo':
        args['species'] = [species]*data.n_obs if isinstance(species,int) else species
    return DataLoader(factory(**args), batch_size=batch_size, shuffle=shuffle,
                      drop_last=drop_last, collate_fn=collate)


def build_trainer(model, loader, config, lora, work, optimizer_options=None):
    from agent.tools.models.epizoo import build_trainer as native_trainer
    from epizoo.train.finetune import FineTuneConfig, LoRAConfig
    cfg = FineTuneConfig(**config)
    for key in ('output_dir','log_file'):
        path = Path(getattr(cfg,key))
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Trainer output paths must be relative to this invocation')
    cfg.output_dir = str(work / cfg.output_dir)
    adapter = LoRAConfig(**lora)
    trainer = native_trainer(model,loader,cfg,adapter)
    for group in trainer.optimizer.param_groups:
        group.update(optimizer_options or {})
    trainer.model._agent_native_lora = asdict(adapter)
    return trainer


def descriptor(model, destination):
    from epiagent.model import EpiAgent
    from epizoo.models.epizoo import EpiZoo
    if not isinstance(model,(EpiAgent,EpiZoo)):
        raise TypeError('Unsupported native model type')
    torch.save(model.state_dict(), destination)
    joint = isinstance(model,EpiZoo)
    return dict(type=type(model).__module__+'.'+type(model).__name__,encoding='model_state',
                file=destination.name,package='epizoo' if joint else 'epiagent',
                config=asdict(model.cfg) if joint else {},lora=getattr(model,'_agent_native_lora',None),
                training=model.training, training_observations=getattr(model,'training_observations',None))
