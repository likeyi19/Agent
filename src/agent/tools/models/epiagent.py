"""Human EpiAgent representation learning with the upstream UFE implementations."""
import numpy as np
import torch
from .weights import state_dict, human_config
from scipy import sparse
from torch.utils.data import DataLoader


def load_model(checkpoint, device, *, continuous=False, config=None):
    from epiagent.model import EpiAgent
    state = state_dict(checkpoint)
    options = human_config(state, config)
    with torch.device('meta'):
        model = EpiAgent(**options, pos_weight_signals=state.get('criterion_SR.pos_weight'))
    if continuous:
        model.criterion_SR = torch.nn.MSELoss()
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device)


def native_tfidf(counts, frequency_path):
    from epiagent.preprocessing import global_TFIDF

    tfidf = global_TFIDF(counts, np.load(frequency_path, allow_pickle=False))
    tfidf.X = tfidf.X.tocsr()
    return tfidf


def prepare(data, frequency_path, *, continuous=False):
    from epiagent.tokenization import tokenization
    from anndata import AnnData
    # Native reciprocal normalization requires floating counts.
    counts = AnnData(sparse.csr_matrix(data.X, dtype=np.float32), obs=data.obs.copy(),
                     var=data.var.copy())
    tfidf = native_tfidf(counts, frequency_path)
    tokenization(tfidf)
    return (tfidf if continuous else counts), tfidf.obs['cell_sentences'].tolist()


def embed(model, sentences, *, device, batch_size, max_length, is_random=True, phase='embedding_inference'):
    from epiagent.dataset import CellDataset, collate_fn
    from epiagent.inference import infer_cell_embeddings
    from agent.tools.training_progress import observe_inference
    dataset = CellDataset(sentences, max_length=max_length, is_random=is_random)
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn)
    return infer_cell_embeddings(model, device, observe_inference(loader, phase=phase))


DI_SCHEDULER = 'NoamLR'


def fine_tune(model, counts, sentences, output_dir, *, steps, device, batch_size,
              max_length, continuous=False, **parameters):
    from epiagent.dataset import CellDatasetForUFE, collate_fn_for_UFE
    from epiagent.train import fine_tune_epiagent_for_UFE
    if continuous:
        from epiagent.dataset import CellDatasetForDI, collate_fn_for_DI
        factory, collate = CellDatasetForDI, collate_fn_for_DI
        model.criterion_SR = torch.nn.MSELoss()
        parameters.setdefault('scheduler', DI_SCHEDULER)
    else:
        factory, collate = CellDatasetForUFE, collate_fn_for_UFE
    dataset = factory(counts, sentences, max_length=max_length, alpha_for_CCA=1, is_random=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate)
    model.train()
    model.criterion_CCA.pos_weight = torch.tensor(1., device=device)
    trained = fine_tune_epiagent_for_UFE(model, loader, num_steps=steps, device=device,
                                         save_dir=str(output_dir), optimizer_fused=torch.device(device).type == 'cuda', **parameters)
    from agent.tools.training_progress import phase
    phase('saving_checkpoint')
    if not hasattr(trained, '_agent_resume'):
        torch.save(trained.state_dict(), output_dir / 'model.pth')
    return trained


def load_classifier(checkpoint, classes, device, *, from_backbone=False, config=None):
    """Restore an exact classifier or initialize its shared encoder from UFE weights."""
    from epiagent.model import EpiAgent_supervised, classifier
    state = (load_model(checkpoint, 'cpu').state_dict() if from_backbone else
             state_dict(checkpoint))
    with torch.device('meta'):
        options = {} if from_backbone else human_config(state, config, supervised=True)
        model = EpiAgent_supervised(num_classes=len(classes), **options)
    if from_backbone:
        # Only the classifier is new. Strict loading checks every shared tensor.
        model.classifier = classifier(model.config.hidden_size, len(classes))
        head = {'classifier.' + k: v for k, v in model.classifier.state_dict().items()}
        state = {k: state[k] for k in model.state_dict() if k not in head} | head
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device)


def classify(model, sentences, *, device, batch_size, max_length, embeddings=True,
             rare_threshold=None):
    from collections import Counter
    from epiagent.dataset import CellDataset, collate_fn
    from epiagent.inference import infer_cell_types, filter_rare_cell_types
    from agent.tools.training_progress import observe_inference
    loader = DataLoader(CellDataset(sentences, max_length=max_length, is_random=True),
                        batch_size=batch_size, collate_fn=collate_fn)
    result = infer_cell_types(model, device, observe_inference(loader, phase='classification_inference'),
                              need_cell_embeddings=embeddings)
    if rare_threshold is not None:
        labels = result['predicted_labels']
        counts = Counter(labels)
        if counts:
            most_frequent = max(counts.values()) / len(labels)
            if rare_threshold > most_frequent:
                raise ValueError(
                    f'rare_threshold={rare_threshold} would remove every predicted category. '
                    f'Set rare_threshold to {most_frequent:.17g} or lower, or disable rare-class filtering.')
        original = np.asarray(result['predicted_probabilities'])
        result['filtered_labels'] = filter_rare_cell_types(
            labels, original.copy(), threshold=rare_threshold)
    return result
