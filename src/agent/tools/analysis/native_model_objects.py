"""Typed construction for direct upstream representation-learning calls."""
from dataclasses import asdict
from numbers import Integral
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


def build_model(package, checkpoint, *, config=None, lora=None, device='cpu',
                architecture=None, classes=None, from_backbone=True, cancer_labels=None):
    from agent.tools.models import epiagent, epizoo
    if package=='epizoo' and architecture=='EpiZooX':
        from agent.tools.models.epizoox import reload
        return reload(checkpoint,config).to(device)
    if package == 'epizoo' and architecture == 'EpiZooCancer':
        from epizoo.data.datasets import encode_cancer_labels
        from epizoo.train.finetune import LoRAConfig

        if from_backbone:
            _, mapping = encode_cancer_labels(cancer_labels or ())
            model = epizoo.initialize_cancer_model(checkpoint, len(mapping), device).to(device)
        else:
            mapping = None
            model = epizoo.load_trained_model(checkpoint, config, LoRAConfig(**(lora or {})), device, cancer=True)
        model._agent_cancer_label_mapping = mapping
        return model
    if package=='epizoo' and architecture=='SEAM':
        from epizoo.models.seam import SEAM, SEAMConfig
        location = Path(__file__).resolve().parents[4]/'third_party/epizoo/config/SEAM_config'
        model = SEAM(SEAMConfig(str(location)))
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=True))
        return model.to(device)
    if architecture == 'EpiAgent_OSP':
        if package != 'epiagent':
            raise ValueError('EpiAgent_OSP requires a human EpiAgent checkpoint')
        from agent.tools.models.epiagent_osp import load_model
        return load_model(checkpoint, config or {}, device, from_backbone=from_backbone)
    if architecture == 'EpiAgent_BC' and package == 'epiagent':
        from agent.tools.models.epiagent_rdi import load_model
        if not config or 'batch_num' not in config:
            raise ValueError('Select the number of reference batches')
        return load_model(checkpoint, config, device, from_backbone=from_backbone)
    if architecture == 'classifier' and package == 'epiagent' and not from_backbone:
        from epiagent.model import classifier
        model = classifier(**config)
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        return model.to(device)
    if architecture in ('EpiAgent_supervised','EpiZooAnno'):
        if not classes or len(set(classes)) != len(classes) or not all(isinstance(v,str) and v for v in classes):
            raise ValueError('Select the exact ordered classifier vocabulary')
        if (architecture == 'EpiAgent_supervised') != (package == 'epiagent'):
            raise ValueError('Classifier model family differs')
        if package == 'epiagent':
            model = epiagent.load_classifier(checkpoint, classes, device, from_backbone=from_backbone)
        elif from_backbone:
            model = epizoo.supervised_from_backbone(epizoo.load_model(checkpoint), len(classes)).to(device)
        else:
            from epizoo.models.epizoo_anno import EpiZooAnno, EpiZooAnnoConfig
            if config['num_classes'] != len(classes):
                raise ValueError('Class vocabulary and checkpoint head dimensions differ')
            with torch.device('meta'):
                model = EpiZooAnno(EpiZooAnnoConfig(**config))
            model.load_state_dict(torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=True),
                                  strict=True, assign=True)
            model.to(device)
        model._agent_classes = list(classes)
        return model
    if architecture == 'EpiAgent_MSE' and package == 'epiagent':
        model = epiagent.load_model(checkpoint, device, continuous=not from_backbone)
        model.criterion_SR = torch.nn.MSELoss()
        return model
    if architecture == 'EpiZooDI' and package == 'epizoo':
        if from_backbone:
            return epizoo.imputation_from_backbone(epizoo.load_model(checkpoint)).to(device)
        from epizoo.train.finetune import LoRAConfig
        return epizoo.load_trained_model(checkpoint, config, LoRAConfig(**(lora or dict(use_embedding=False,
            use_transformer=False,use_decoder=False))), device, continuous=True)
    if architecture is not None:
        raise ValueError('Unsupported native model architecture')
    if package == 'epiagent':
        if config or lora:
            raise ValueError('Human EpiAgent uses its pretrained UFE architecture')
        return epiagent.load_model(checkpoint, device)
    if lora is None:
        return epizoo.load_model(checkpoint, device=device)
    from epizoo.train.finetune import LoRAConfig
    return epizoo.load_trained_model(checkpoint, config, LoRAConfig(**lora), device)


def build_loader(data, *, package, dataset=None, sentence_key=None, species=None, dataset_kwargs=None, batch_size=1, label_column=None, classes=None,
                 shuffle=False, drop_last=False, batch_column=None, predicted_sentence_key=None, condition_column="condition",
                 cancer_column=None, cancer_label_mapping=None):
    from epiagent import dataset as human
    from epizoo.data import datasets as joint
    if isinstance(data, (joint.CellDatasetCancer, joint.InferenceCellDatasetCancer)):
        if package != 'epizoo' or dataset or dataset_kwargs or sentence_key or cancer_column or cancer_label_mapping:
            raise ValueError('Select the accepted native cancer dataset with its bound sentences and cancer IDs.')
        collate = joint.collate_fn_cancer if isinstance(data, joint.CellDatasetCancer) else joint.inference_collate_fn_cancer
        return DataLoader(data, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, collate_fn=collate)
    if isinstance(data,(joint.CellDatasetJoint,joint.InferenceCellDatasetJoint)):
        if package != 'epizoo' or dataset or dataset_kwargs or sentence_key:
            raise ValueError('Select the accepted EpiZoo joint dataset with its bound maps and sentences.')
        collate = joint.collate_fn_x if isinstance(data,joint.CellDatasetJoint) else joint.inference_collate_fn_x
        return DataLoader(data,batch_size=batch_size,shuffle=shuffle,drop_last=drop_last,collate_fn=collate)
    if isinstance(data, (human.CellDatasetForOSP, human.TestCellDatasetForOSP)):
        if package != 'epiagent':
            raise ValueError('OSP datasets require the EpiAgent loader')
        if dataset or dataset_kwargs or sentence_key:
            raise ValueError('Accepted OSP Dataset already owns its sentences and configuration')
        collate = human.collate_fn_for_OSP if isinstance(data, human.CellDatasetForOSP) else human.collate_fn_for_OSP_test
        return DataLoader(data, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, collate_fn=collate)
    if package=='epizoo' and dataset=='SEAMDataset':
        options = dict(dataset_kwargs or {})
        if set(options) - {'max_length'}:
            raise ValueError('SEAM sequence loader supports the installed tokenizer and native maximum length.')
        cfg_path = Path(__file__).resolve().parents[4]/'third_party/epizoo/config/SEAM_config'
        sequences = data if isinstance(data,list) else data.obs[sentence_key].tolist()
        return DataLoader(joint.SEAMDataset(sequences,str(cfg_path),**options),batch_size=batch_size,
                          collate_fn=joint.collate_fn_seam,shuffle=shuffle,drop_last=drop_last)
    choices = {'epiagent': {'CellDataset': (human.CellDataset,human.collate_fn),
                            'CellDatasetForSCA': (human.CellDatasetForSCA,human.collate_fn_for_SCA),
                            'TestCellDatasetForOSP': (human.TestCellDatasetForOSP,human.collate_fn_for_OSP_test),
                            'CellDatasetForOSP': (human.CellDatasetForOSP,human.collate_fn_for_OSP),
                            'TestCellDatasetForRDI': (human.TestCellDatasetForRDI,human.collate_fn_for_RDI_test),
                            'CellDatasetForRDI': (human.CellDatasetForRDI,human.collate_fn_for_RDI),
                            'CellDatasetForDI': (human.CellDatasetForDI,human.collate_fn_for_DI),
                            'CellDatasetForUFE': (human.CellDatasetForUFE,human.collate_fn_for_UFE)},
               'epizoo': {'InferenceCellDatasetJoint':(joint.InferenceCellDatasetJoint,joint.inference_collate_fn_x),
                          'CellDatasetJoint':(joint.CellDatasetJoint,joint.collate_fn_x),
                          'InferenceCellDatasetX':(joint.InferenceCellDatasetX,joint.inference_collate_fn_x),
                          'CellDatasetX':(joint.CellDatasetX,joint.collate_fn_x),
                          'InferenceCellDataset': (joint.InferenceCellDataset,joint.inference_collate_fn),
                          'InferenceCellDatasetCancer': (joint.InferenceCellDatasetCancer, joint.inference_collate_fn_cancer),
                          'CellDatasetCancer': (joint.CellDatasetCancer, joint.collate_fn_cancer),
                          'CellDatasetAnno': (joint.CellDatasetAnno,joint.collate_fn_anno),
                          'CellDatasetDI': (joint.CellDatasetDI,joint.collate_fn),
                          'CellDataset': (joint.CellDataset,joint.collate_fn)}}
    factory, collate = choices[package][dataset]
    args = dict(dataset_kwargs or {}, cell_sentences=data.obs[sentence_key].tolist())
    if cancer_column is not None:
        if dataset not in ('CellDatasetCancer', 'InferenceCellDatasetCancer') or 'cancer_type' in args:
            raise ValueError('Select one cancer ID source for the native cancer dataset.')
        values = data.obs[cancer_column].tolist()
        if cancer_label_mapping is None:
            if any(type(value) is not int or value < 0 for value in values):
                raise ValueError('Select integer cancer IDs or provide the exact saved cancer-label mapping.')
            args['cancer_type'] = values
        else:
            args['cancer_type'], _ = joint.encode_cancer_labels(values, cancer_label_mapping)
    if dataset == 'CellDatasetForOSP' or dataset == 'TestCellDatasetForOSP' and condition_column is not None:
        args['condition'] = data.obs[condition_column].tolist()
    if dataset == 'CellDatasetForOSP':
        args.update(adata=data, predicted_cell_sentences=data.obs[predicted_sentence_key or 'predicted_cell_indices'].tolist(),
                    label_for_classification=data.obs['label_for_classification'].tolist())
    if dataset in ('CellDatasetForRDI', 'TestCellDatasetForRDI') and batch_column:
        args['batch_ids'] = data.obs[batch_column].tolist()
    if dataset == 'CellDatasetForRDI':
        args.update(adata=data, predicted_cell_sentences=data.obs[predicted_sentence_key or 'predicted_cell_sentences'].tolist())
    if label_column is not None:
        labels = data.obs[label_column].tolist()
        if classes is not None:
            if len(set(classes)) != len(classes):
                raise ValueError('Duplicate classifier class names')
            indices = {label:i for i,label in enumerate(classes)}
            labels = [indices[label] for label in labels]
        args['cell_types' if dataset == 'CellDatasetForSCA' else 'labels'] = labels
    if dataset in ('CellDatasetForUFE','CellDatasetForDI','CellDatasetDI'):
        args['adata'] = data
    if dataset == 'CellDatasetDI':
        args['species'] = species
    elif package == 'epizoo' and dataset not in ('CellDatasetAnno','CellDatasetX','InferenceCellDatasetX'):
        args['species'] = [species]*data.n_obs if isinstance(species,int) else species
    native_dataset = factory(**args)
    if cancer_label_mapping is not None:
        if cancer_column is None:
            raise ValueError('A cancer-label mapping needs an observed label field.')
        native_dataset._agent_cancer_label_mapping = dict(cancer_label_mapping)
    return DataLoader(native_dataset, batch_size=batch_size, shuffle=shuffle,
                      drop_last=drop_last, collate_fn=collate)


def build_trainer(model, loader, config, lora, work, optimizer_options=None, annotation=False,
                  val_loader=None, posttraining=False, cancer=False):
    from agent.tools.models.epizoo import build_trainer as native_trainer
    from epizoo.train.finetune import FineTuneConfig, LoRAConfig
    from epizoo.train.annotation import AnnotationTrainConfig, EpiZooAnnotationTrainer
    from epizoo.train.posttrain import EpiZooXPostTrainConfig, EpiZooXPostTrainer
    from epizoo.train.cancer import CancerTrainConfig
    from epizoo.models.epizoo_cancer import EpiZooCancer
    from epizoo.data.datasets import CellDatasetCancer
    cfg = (CancerTrainConfig if cancer else EpiZooXPostTrainConfig if posttraining else
           AnnotationTrainConfig if annotation else FineTuneConfig)(**config)
    for key in ('output_dir','log_file'):
        path = Path(getattr(cfg,key))
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Trainer output paths must be relative to this invocation')
    cfg.output_dir = str(work / cfg.output_dir)
    adapter = LoRAConfig(**lora)
    if cancer:
        if not isinstance(model, EpiZooCancer) or not isinstance(loader.dataset, CellDatasetCancer):
            raise ValueError('Select EpiZooCancer and CellDatasetCancer for the native cancer trainer.')
        if any(not isinstance(value, Integral) or isinstance(value, bool) or not 0 <= value < model.cfg.num_cancer_types
               for value in loader.dataset.cancer_type):
            raise ValueError('Dataset cancer IDs must be valid embedding indices for the selected model.')
        check_cancer_loader(model, loader)
    if posttraining:
        if lora or val_loader:
            raise ValueError('EpiZooX native post-training takes no LoRA adapter or validation loader.')
        trainer = EpiZooXPostTrainer(model,loader,cfg)
    elif annotation:
        if lora:
            raise ValueError('EpiZooAnno trainer has no LoRA configuration')
        trainer = EpiZooAnnotationTrainer(model, loader, val_loader=val_loader, cfg=cfg)
        trainer.optimizer_updates = 0
        def observe(*args):
            trainer.optimizer_updates += 1
        trainer.optimizer.register_step_post_hook(observe)
    else:
        trainer = native_trainer(model,loader,cfg,adapter)
    for group in trainer.optimizer.param_groups:
        group.update(optimizer_options or {})
    if not annotation and not posttraining:
        saved_adapter = getattr(model, '_agent_native_lora', None) if cancer and not lora else None
        trainer.model._agent_native_lora = saved_adapter or asdict(adapter)
    return trainer


def check_cancer_loader(model, loader):
    from epizoo.models.epizoo_cancer import EpiZooCancer

    if isinstance(model, EpiZooCancer):
        bound = getattr(getattr(loader, 'dataset', None), '_agent_cancer_label_mapping', None)
        saved = getattr(model, '_agent_cancer_label_mapping', None)
        if bound is not None and saved is not None and bound != saved:
            raise ValueError('The native DataLoader mapping differs from the selected EpiZooCancer model.')


def descriptor(model, destination):
    from epiagent.model import EpiAgent, EpiAgent_supervised, EpiAgent_BC, EpiAgent_OSP, classifier
    from epizoo.models.epizoo import EpiZoo
    from epizoo.models.epizoo_anno import EpiZooAnno
    from epizoo.models.epizoo_di import EpiZooDI
    from epizoo.models.epizoo_x import EpiZooX
    from epizoo.models.seam import SEAM
    from epizoo.models.epizoo_cancer import EpiZooCancer
    if not isinstance(model,(EpiAgent,EpiAgent_supervised,EpiZoo,EpiZooAnno,EpiZooX,SEAM,classifier)):
        raise TypeError('Unsupported native model type')
    torch.save(model.state_dict(), destination)
    joint = isinstance(model,(EpiZoo,EpiZooAnno,EpiZooX,SEAM))
    architecture = type(model).__name__ if isinstance(model,(EpiAgent_supervised,EpiZooAnno,EpiZooDI,EpiZooX,SEAM,EpiZooCancer)) else None
    if isinstance(model,EpiAgent) and isinstance(model.criterion_SR,torch.nn.MSELoss):
        architecture = 'EpiAgent_MSE'
    config = asdict(model.cfg) if joint else {}
    if isinstance(model, EpiAgent_OSP):
        architecture, config = 'EpiAgent_OSP', model._agent_osp_config
    if isinstance(model, EpiAgent_BC):
        architecture, config = 'EpiAgent_BC', model._agent_rdi_config
    if isinstance(model, classifier):
        architecture, config = 'classifier', dict(embedding_dim=model.fc1.in_features,num_classes=model.fc3.out_features)
    result = dict(type=type(model).__module__+'.'+type(model).__name__,encoding='model_state',
                file=destination.name,package='epizoo' if joint else 'epiagent',
                config=config,lora=getattr(model,'_agent_native_lora',None),
                architecture=architecture, classes=getattr(model,"_agent_classes",None), training=model.training, training_observations=getattr(model,'training_observations',None))
    if isinstance(model, EpiAgent) and hasattr(model, '_agent_training_config'):
        result['training_config'] = model._agent_training_config
    if isinstance(model, EpiZooCancer):
        result['cancer_label_mapping'] = getattr(model, '_agent_cancer_label_mapping', None)
    return result
