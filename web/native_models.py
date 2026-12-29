"""Construct native models using the same loaders as the research runtime."""
from pathlib import Path

from torch.utils.data import DataLoader
from science.models import epiagent, epizoo, epizoox, osp, rdi, sequences
from science.models.weights import model_state


def build_model(binding):
    path = binding["path"]
    device = binding.get("device", "cpu")
    architecture = binding.get("architecture") or binding.get("model_name")
    config = dict(binding.get("config") or {})
    if "batch_num" in binding:
        config["batch_num"] = binding["batch_num"]
    backbone = binding.get("from_backbone")
    if architecture == "SEAM":
        return sequences.load_seam(path).to(device)
    if architecture == "EpiZooSeq":
        from zipfile import ZipFile, is_zipfile
        import numpy as np
        if is_zipfile(path):
            with ZipFile(path) as bundle:
                if "model.json" in bundle.namelist():
                    return sequences._bundle(path)[0].to(device)
        vectors = binding["group_embeddings"]
        if isinstance(vectors, dict):
            vectors = np.load(vectors["path"], allow_pickle=False)
        return sequences._model(np.asarray(vectors), config, path,
                                fresh=binding.get("model_name") == "SEAM" or binding.get("source") == "seam").to(device)
    state = model_state(path)
    classes = binding.get("classes")
    if architecture == "EpiZooX":
        return epizoox.restore(state, config).to(device)
    if binding["package"] == "epizoo":
        labels = binding.get("cancer_labels")
        return epizoo.load_model(state, device, config, classes=classes, lora=binding.get("lora"),
                                 continuous=architecture == "EpiZooDI", cancer_types=len(labels) if labels else None,
                                 from_backbone=(classes is not None and binding.get("model_name")=="EpiZoo") if backbone is None else backbone)
    if architecture in ("EpiAgent_OSP", "EpiAgent_BC"):
        module = osp if architecture == "EpiAgent_OSP" else rdi
        return module.load_model(state, config, device, from_backbone=backbone)
    if architecture == "classifier":
        from epiagent.model import classifier
        config.setdefault("embedding_dim", state["fc1.weight"].shape[1])
        config.setdefault("num_classes", state["fc3.weight"].shape[0])
        model = classifier(**config)
        model.load_state_dict(state)
        return model.to(device)
    if architecture == "EpiAgent_supervised" or classes is not None or any(k.startswith("classifier.") for k in state):
        if backbone is None:
            backbone = not any(key.startswith("classifier.") for key in state)
        if classes is None:
            classes = range(state["classifier.fc3.weight"].shape[0])
        return epiagent.load_classifier(state, classes, device, config=config, from_backbone=backbone)
    return epiagent.load_model(state, device, config=config, continuous=architecture == "EpiAgent_MSE",
                               from_backbone=bool(backbone))


SIGNAL_DATASETS = {'CellDatasetForUFE', 'CellDatasetForDI', 'CellDatasetDI', 'CellDatasetForOSP', 'CellDatasetForRDI'}


def build_loader(data, *, package, dataset=None, sentence_key=None, species=None, dataset_kwargs=None, batch_size=1, label_column=None, classes=None,
                 shuffle=False, drop_last=False, batch_column=None, predicted_sentence_key=None, condition_column="condition",
                 cancer_column=None, cancer_label_mapping=None):
    from epiagent import dataset as human
    from epizoo.data import datasets as joint
    if package=='epizoo' and dataset=='SEAMDataset':
        options = dict(dataset_kwargs or {})
        cfg_path = sequences.CONFIG
        dna = data.obs[sentence_key].tolist()
        return DataLoader(joint.SEAMDataset(dna,str(cfg_path),**options),batch_size=batch_size,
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
            args['cancer_type'] = values
        else:
            args['cancer_type'], _ = joint.encode_cancer_labels(values, cancer_label_mapping)
    if dataset == 'CellDatasetForOSP' or dataset == 'TestCellDatasetForOSP' and condition_column is not None:
        args['condition'] = data.obs[condition_column].tolist()
    if dataset == 'CellDatasetForOSP':
        args.update(predicted_cell_sentences=data.obs[predicted_sentence_key or 'predicted_cell_indices'].tolist(),
                    label_for_classification=data.obs['label_for_classification'].tolist())
    if dataset in ('CellDatasetForRDI', 'TestCellDatasetForRDI') and batch_column:
        args['batch_ids'] = data.obs[batch_column].tolist()
    if dataset == 'CellDatasetForRDI':
        args.update(predicted_cell_sentences=data.obs[predicted_sentence_key or 'predicted_cell_sentences'].tolist())
    if label_column is not None:
        labels = data.obs[label_column].tolist()
        if classes is not None:
            if len(set(classes)) != len(classes):
                raise ValueError('Duplicate classifier class names')
            indices = {label:i for i,label in enumerate(classes)}
            labels = [indices[label] for label in labels]
        args['cell_types' if dataset == 'CellDatasetForSCA' else 'labels'] = labels
    if dataset in SIGNAL_DATASETS:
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


def trainer_paths(cfg, work):
    from science.models.history import directory

    for key in ('output_dir','log_file'):
        if getattr(cfg, key, None) is None:
            continue
        path = Path(getattr(cfg,key))
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Trainer output paths must be relative to this invocation')
    # 只有完成的权重交给中断恢复，原生日志仍写到工作目录。
    relative = Path(cfg.output_dir)
    if cfg.log_file:
        log = work / relative / cfg.log_file
        log.parent.mkdir(parents=True, exist_ok=True)
        cfg.log_file = str(log)
    cfg.output_dir = str(directory(work.parent) / relative)


def build_trainer(model, loader, config, lora, work, optimizer_options=None, annotation=False,
                  val_loader=None, posttraining=False, cancer=False):
    from epizoo.train.finetune import EpiZooFinetuneTrainer
    from epizoo.train.cancer import EpiZooCancerTrainer
    from epizoo.train.finetune import FineTuneConfig
    from epizoo.train.annotation import AnnotationTrainConfig, EpiZooAnnotationTrainer
    from epizoo.train.posttrain import EpiZooXPostTrainConfig, EpiZooXPostTrainer
    from epizoo.train.cancer import CancerTrainConfig
    cfg = (CancerTrainConfig if cancer else EpiZooXPostTrainConfig if posttraining else
           AnnotationTrainConfig if annotation else FineTuneConfig)(**config)
    trainer_paths(cfg, work)
    if cancer:
        check_cancer_loader(model, loader)
    if posttraining:
        if lora or val_loader:
            raise ValueError('EpiZooX native post-training takes no LoRA adapter or validation loader.')
        trainer = EpiZooXPostTrainer(model,loader,cfg)
    elif annotation:
        if lora:
            raise ValueError('EpiZooAnno trainer has no LoRA configuration')
        trainer = EpiZooAnnotationTrainer(model, loader, val_loader=val_loader, cfg=cfg)
    else:
        trainer, _ = epizoo.make_trainer(EpiZooCancerTrainer if cancer else EpiZooFinetuneTrainer,
                                         model, loader, cfg, lora)
    if optimizer_options:
        for group in trainer.optimizer.param_groups:
            group.update(optimizer_options)
    return trainer


def check_cancer_loader(model, loader):
    from epizoo.models.epizoo_cancer import EpiZooCancer

    if isinstance(model, EpiZooCancer):
        bound = getattr(getattr(loader, 'dataset', None), '_agent_cancer_label_mapping', None)
        saved = getattr(model, '_agent_cancer_label_mapping', None)
        if bound is not None and saved is not None and bound != saved:
            raise ValueError('The native DataLoader mapping differs from the selected EpiZooCancer model.')
