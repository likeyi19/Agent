"""Human EpiAgent representation learning with the upstream UFE implementations."""
import numpy as np
import torch
from scipy import sparse
from torch.utils.data import DataLoader


def load_model(checkpoint, device):
    from epiagent.model import EpiAgent
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    unit_weight = torch.tensor(1.)
    with torch.device('meta'):
        model = EpiAgent(pos_weight_for_RLM=unit_weight, pos_weight_for_CCA=unit_weight)
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device)


def prepare(data, frequency_path):
    from epiagent.preprocessing import global_TFIDF
    from epiagent.tokenization import tokenization
    from anndata import AnnData
    # Native reciprocal normalization requires floating counts.
    counts = AnnData(sparse.csr_matrix(data.X, dtype=np.float32), obs=data.obs.copy(),
                     var=data.var.copy())
    tfidf = global_TFIDF(counts, np.load(frequency_path, allow_pickle=False))
    tfidf.X = tfidf.X.tocsr()
    tokenization(tfidf)
    return counts, tfidf.obs['cell_sentences'].tolist()


def embed(model, sentences, *, device, batch_size, max_length):
    from epiagent.dataset import CellDataset, collate_fn
    from epiagent.inference import infer_cell_embeddings
    dataset = CellDataset(sentences, max_length=max_length)
    return infer_cell_embeddings(model, device, DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn))


def fine_tune(model, counts, sentences, output_dir, *, steps, device, batch_size,
              max_length, **parameters):
    from epiagent.dataset import CellDatasetForUFE, collate_fn_for_UFE
    from epiagent.train import fine_tune_epiagent_for_UFE
    dataset = CellDatasetForUFE(counts, sentences, max_length=max_length, alpha_for_CCA=1)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn_for_UFE)
    model.train()
    model.criterion_CCA.pos_weight = torch.tensor(1., device=device)
    trained = fine_tune_epiagent_for_UFE(model, loader, num_steps=steps, device=device,
                                         save_dir=str(output_dir), optimizer_fused=torch.device(device).type == 'cuda',
                                         offload_optimizer_state=torch.device(device).type == 'cuda', **parameters)
    torch.save(trained.state_dict(), output_dir / 'model.pth')
    return trained
