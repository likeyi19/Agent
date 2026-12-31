"""模型原生推理及按细胞、特征轴写出结果。"""

from pathlib import Path
import anndata as ad
import h5py
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from science.progress import batches
from .weights import read_json


def inference_loader(method, sentences, species, max_length, batch_size):
    if method == "epiagent":
        from epiagent.dataset import CellDataset, collate_fn

        dataset = CellDataset(sentences, max_length=max_length, is_random=True)
    else:
        from epizoo.data.datasets import InferenceCellDataset, inference_collate_fn as collate_fn

        dataset = InferenceCellDataset(
            sentences, [int(species == "mouse")] * len(sentences), max_length=max_length, random_sample=True
        )
    return DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn)


def embed(adata, model, method, loader, device):
    loader = batches(loader)
    if method == "epiagent":
        from epiagent.inference import infer_cell_embeddings

        values = infer_cell_embeddings(model, device, loader)
    else:
        from epizoo.inference.embeddings import extract_cell_embeddings

        values = extract_cell_embeddings(model, loader, device=device, show_progress=False)
    return ad.AnnData(obs=adata.obs.copy(), obsm={"X_" + method: values})


def classify(adata, model, method, loader, device, classes, embeddings, rare_threshold):
    loader = batches(loader)
    if method == "epiagent":
        from epiagent.inference import infer_cell_types, filter_rare_cell_types

        result = infer_cell_types(model, device, loader, need_cell_embeddings=embeddings)
        if rare_threshold is not None:
            result["filtered_labels"] = filter_rare_cell_types(
                result["predicted_labels"],
                np.array(result["predicted_probabilities"], copy=True),
                threshold=rare_threshold,
            )
    else:
        from epizoo.inference.annotation import predict_cell_types

        result = predict_cell_types(
            model, loader, device=device, return_cell_emb=embeddings, show_progress=False
        )
    probs = np.asarray(result["predicted_probabilities"])
    output = ad.AnnData(obs=adata.obs.copy())
    for key in ("predicted", "filtered"):
        if key + "_labels" in result:
            indices = np.asarray(result[key + "_labels"])
            output.obs[method + "_" + key + "_index"] = indices
            output.obs[method + "_" + key + "_cell_type"] = np.asarray(classes)[indices]
    output.obs[method + "_confidence"] = probs.max(axis=1)
    output.obsm[method + "_class_probabilities"] = probs
    output.uns[method + "_classifier"] = dict(classes=list(classes))
    if embeddings:
        output.obsm["X_" + method + "_classifier"] = result["cell_embeddings"]
    return output


def feature_indices(data, features=None, top_n=None):
    """指定特征遵循输入顺序；按总量选取时保留并列特征的原顺序。"""
    if features is not None:
        names = pd.Index(features)
        columns = data.var_names.get_indexer_for(names)
        if (columns < 0).any():
            raise KeyError(names[~names.isin(data.var_names)].tolist())
        return columns
    if top_n is not None:
        sums = np.asarray(data.X.sum(axis=0, dtype=np.float64)).ravel()
        return np.argsort(-sums, kind="stable")[:top_n]
    return np.arange(data.n_vars)


def impute(
    adata,
    model,
    method,
    data,
    sentences,
    species,
    max_length,
    batch_size,
    device,
    out_dir,
    features,
    top_n,
    decoder_ccres,
    embeddings,
):
    if decoder_ccres is not None:
        if isinstance(decoder_ccres, str) and not decoder_ccres.endswith(".json"):
            decoder_ccres = pd.read_csv(decoder_ccres, sep="\t", header=None)[0]
        data = data[:, list(read_json(decoder_ccres))]
    columns = (
        feature_indices(data, features, top_n) if features is not None or top_n is not None else slice(None)
    )
    output = ad.AnnData(
        obs=adata.obs.copy(),
        var=data.var.iloc[columns].copy(),
        uns={"matrix_semantics": "imputed_tfidf", "method": method},
    )
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    path = Path(out_dir) / "imputed.h5ad"
    output.write_h5ad(path)
    with h5py.File(path, "r+") as h:
        for start in batches(range(0, data.n_obs, batch_size)):
            end = min(start + batch_size, data.n_obs)
            loader = inference_loader(method, sentences[start:end], species, max_length, batch_size)
            if method == "epiagent":
                from epiagent.inference import infer_reconstructed_signals

                batch = infer_reconstructed_signals(model, device, loader, need_cell_embeddings=embeddings)
            else:
                from epizoo.inference.signals import predict_signals

                batch = predict_signals(
                    model,
                    loader,
                    device=device,
                    apply_sigmoid=False,
                    return_cell_emb=embeddings,
                    show_progress=False,
                )
            signals = batch["predicted_signals"]
            if signals.shape[1] != data.n_vars:
                raise ValueError("Supply the ordered feature axis for this decoder.")
            arrays = {"X": signals[:, columns]}
            if embeddings:
                arrays["obsm/X_" + method] = batch["cell_embeddings"]
            write_batch(h, data.n_obs, start, arrays)


def write_batch(h, n, start, arrays):
    for key, values in arrays.items():
        if start == 0:
            ds = h.create_dataset(key, shape=(n, values.shape[1]), dtype=values.dtype, chunks=True)
            ds.attrs.update({"encoding-type": "array", "encoding-version": "0.2.0"})
        h[key][start : start + len(values)] = values
