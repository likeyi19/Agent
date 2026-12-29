"""复用已有序列或按原生算法准备模型输入。"""

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from science.data.ccre import prepare_ccre_matrix
from scipy import sparse


def read_sentences(adata, sentence_key):
    return [json.loads(x) if isinstance(x, str) else list(x) for x in adata.obs[sentence_key]]


def prepare(
    adata,
    method,
    species,
    *,
    frequency,
    filter_index,
    cell_number,
    species_offset,
    vocabulary,
    layer,
    input_scale,
    sentence_key,
    continuous=False,
    need_counts=False,
):
    if method == "epizoo_cancer" and species != "human":
        raise ValueError("EpiZooCancer uses the human decoder and vocabulary.")
    sentences = None
    if sentence_key:
        sentences = read_sentences(adata, sentence_key)
        if not continuous and not need_counts:
            return None, sentences
    data = matrix(adata, vocabulary, layer)
    return _prepare_matrix(
        data,
        method,
        species,
        frequency,
        cell_number,
        filter_index,
        species_offset,
        input_scale,
        sentences,
        continuous,
        need_counts,
    )


def _prepare_matrix(
    data,
    method,
    species,
    frequency,
    cell_number,
    filter_index,
    species_offset,
    input_scale,
    sentences=None,
    continuous=False,
    need_counts=False,
):
    x = data.X
    if sentences is not None and not continuous:
        return data, sentences
    if input_scale == "tfidf":
        tfidf = data
    else:
        if frequency is None:
            raise ValueError("Supply the model document frequencies or an already prepared input.")
        if isinstance(frequency, (str, Path)):
            frequency = np.load(frequency, allow_pickle=False)
        df = np.asarray(frequency, dtype=np.float32).reshape(-1)
        if method == "epiagent":
            from epiagent.preprocessing import global_TFIDF

            tfidf = global_TFIDF(data, df)
            tfidf.X = tfidf.X.tocsr()
        else:
            from epizoo.data.processing import compute_idf, compute_tfidf_matrix

            if cell_number is None:
                raise ValueError("EpiZoo IDF needs the cell count of the frequency corpus.")
            tfidf = ad.AnnData(
                compute_tfidf_matrix(x, compute_idf(df, cell_number), scale_factor=10000.0).tocsr(),
                obs=data.obs,
                var=data.var,
            )
    if method == "epiagent":
        if sentences is None:
            from epiagent.tokenization import tokenization

            tokenization(tfidf, num_cCREs=tfidf.n_vars)
            sentences = tfidf.obs.pop("cell_sentences").tolist()
    else:
        from epizoo.data.processing import _build_cell_sentences

        if filter_index is not None:
            if isinstance(filter_index, (str, Path)):
                filter_index = pd.read_csv(filter_index, usecols=["idx"])["idx"]
            tfidf = tfidf[:, np.asarray(filter_index)].copy()
        if sentences is None:
            offset = species_offset if species == "mouse" else 0
            sentences = _build_cell_sentences(tfidf.X, 4 + offset)
    # 分类、表示提取和仅用序列的训练无需继续持有完整的细胞 × cCRE 矩阵。
    if continuous:
        return tfidf, sentences
    return (data if need_counts else None), sentences


def labels(adata, column, table=None, cell_id=None):
    frame = adata.obs if table is None else table
    if cell_id:
        frame = frame.set_index(cell_id)
    result = frame[column].reindex(adata.obs_names)
    if result.isna().any():
        raise ValueError("Some selected cells have no training label. Align or select labeled cells first.")
    return result.astype(str).to_numpy()


def encode(values, classes):
    codes = pd.Index(classes).get_indexer(values)
    if (codes < 0).any():
        raise ValueError(f"Labels absent from classifier vocabulary: {np.unique(values[codes < 0])}")
    return codes


def matrix(adata, vocabulary=None, layer=None):
    if vocabulary:
        adata = prepare_ccre_matrix(adata, vocabulary, layer=layer)
        layer = None
    x = sparse.csr_matrix(adata.X if layer is None else adata.layers[layer], dtype=np.float32)
    if not x.has_canonical_format or not x.data.all():
        x = x.copy()
        x.sum_duplicates()
        x.eliminate_zeros()
    return ad.AnnData(x, obs=adata.obs[[]], var=adata.var[[]])


def signals(
    adata,
    frequency=None,
    vocabulary=None,
    layer=None,
    input_scale="counts",
    sentence_key=None,
    *,
    sequence_only=False,
):
    return prepare(
        adata,
        "epiagent",
        "human",
        frequency=frequency,
        filter_index=None,
        cell_number=None,
        species_offset=None,
        vocabulary=vocabulary,
        layer=layer,
        input_scale=input_scale,
        sentence_key=sentence_key,
        continuous=not sequence_only,
    )


def matching_data(data, obs, columns, sentences):
    data.obs = obs[columns].copy()
    data.obs["cell_sentences"] = [x if isinstance(x, str) else json.dumps(x) for x in sentences]


def read_pairs(value):
    if isinstance(value, (str, Path)):
        keys = (
            "source_cell",
            "target_cell",
            "target_gene",
            "original_cell_id",
            "matched_cell_id",
            "training_row",
        )
        return pd.read_csv(value, dtype=dict.fromkeys(keys, str), keep_default_na=False)
    return value


def prediction_inputs(adata, frequency, vocabulary, layer, input_scale, sentence_key):
    if not sentence_key:
        return signals(adata, frequency, vocabulary, layer, input_scale, sentence_key)
    from science.data.ccre import _vocabulary

    names = _vocabulary(vocabulary)[1] if vocabulary else adata.var_names
    return ad.AnnData(var=pd.DataFrame(index=names)), adata.obs[sentence_key].tolist()
