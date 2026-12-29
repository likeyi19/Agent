"""在同一 TF-IDF 尺度上按条件比较，预测矩阵按行读取。"""

from contextlib import contextmanager
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def _blocks(n, width):
    # 仅决定单次计算的工作内存，不截取观测或特征。
    step = max(1, 4_194_304 // width)
    for start in range(0, n, step):
        yield slice(start, start + step)


def _dense(block):
    return block.toarray() if sparse.issparse(block) else np.asarray(block)


@contextmanager
def prediction(value):
    if isinstance(value, (str, Path)):
        data = ad.read_h5ad(value, backed="r")
        try:
            yield data
        finally:
            data.file.close()
    else:
        yield value


def mean_signal(x, rows):
    total = np.zeros(x.shape[1], dtype=np.float64)
    for section in _blocks(len(rows), x.shape[1]):
        block = x[rows[section]]
        total += np.asarray(block.sum(axis=0, dtype=np.float64)).ravel()
    return total / len(rows)


def groups(pred, context_column, target_column):
    frame = pd.DataFrame(index=pred.obs_names)
    frame["target"] = (
        pred.obs[target_column] if target_column else pred.uns.get("stimulated_label", "stimulated")
    )
    frame["context"] = pred.obs[context_column] if context_column else "pooled"
    return frame.groupby(["context", "target"], sort=False, observed=True, dropna=False).indices.items()


def summarize_response(
    predicted, out_dir, *, reference=None, context_column=None, target_column=None, layer=None
):
    overview = []
    with prediction(predicted) as pred:
        if target_column is None and "target_gene" in pred.obs:
            target_column = "target_gene"
        cells = pd.Index(pred.obs.get("query_cell_id", pred.obs_names))
        with (Path(out_dir) / "means.csv").open("w") as stream:
            for (context, target), rows in groups(pred, context_column, target_column):
                values = mean_signal(pred.X, rows)
                result = dict(
                    context=context, target=target, cells=len(rows), mean=values.mean(), sd=values.std()
                )
                table = pd.DataFrame(
                    dict(context=context, target=target, ccre=pred.var_names, predicted_mean=values)
                )
                if reference is not None:
                    aligned = reference[cells[rows], pred.var_names]
                    source = aligned.X if layer is None else aligned.layers[layer]
                    control = np.asarray(source.mean(axis=0, dtype=np.float64)).ravel()
                    table["control_mean"] = control
                    table["change"] = values - control
                    result.update(
                        mean_change=table.change.mean(),
                        increased=int((values > control).sum()),
                        decreased=int((values < control).sum()),
                    )
                table.to_csv(stream, index=False, header=not overview)
                overview.append(result)
    pd.DataFrame(overview).to_csv(Path(out_dir) / "summary.csv", index=False)


def rank_measured_features(rest, truth):
    from episcanpy.tools import rank_features

    signals = sparse.vstack([rest.X, truth.X], format="csr")
    present = np.flatnonzero(signals.getnnz(axis=0))
    if min(rest.n_obs, truth.n_obs) < 2 or not len(present):
        return np.empty(0, dtype=int), np.empty(0)
    contrast = ad.AnnData(
        signals[:, present],
        obs=pd.DataFrame(
            dict(condition=pd.Categorical(["rest"] * rest.n_obs + ["stim"] * truth.n_obs)),
            index=rest.obs_names.append(truth.obs_names),
        ),
        var=pd.DataFrame(index=rest.var_names[present]),
    )
    rank_features(
        contrast,
        groupby="condition",
        groups=["stim"],
        reference="rest",
        omic="ATAC",
        use_raw=False,
        n_features=len(present),
    )
    ranked = contrast.uns["rank_features_groups"]
    return rest.var_names.get_indexer(ranked["names"]["stim"]), ranked["scores"]["stim"]


def _rank_pt_features(rest, truth):
    """Run the PT notebook's measured contrast once on the entire decoder axis."""
    import scanpy as sc

    if min(rest.n_obs, truth.n_obs) < 2:
        return np.empty(0, dtype=int), pd.DataFrame(columns=["scores", "pvals_adj", "logfoldchanges"])
    contrast = ad.AnnData(
        sparse.vstack([rest.X, truth.X], format="csr"),
        obs=pd.DataFrame(
            {"condition": pd.Categorical(["control"] * rest.n_obs + ["perturbed"] * truth.n_obs)},
            index=rest.obs_names.append(truth.obs_names),
        ),
        var=rest.var,
    )
    sc.tl.rank_genes_groups(
        contrast,
        groupby="condition",
        groups=["perturbed"],
        reference="control",
        method="wilcoxon",
        use_raw=False,
    )
    result = contrast.uns["rank_genes_groups"]
    indices = rest.var_names.get_indexer(result["names"]["perturbed"])
    return indices, pd.DataFrame(
        {key: result[key]["perturbed"] for key in ("scores", "pvals_adj", "logfoldchanges")}
    )


class PredictionRows:
    """原生 OSP 仅在计算 OT 时访问所选列。"""

    def __init__(self, x, rows):
        self.x, self.rows = x, rows
        self.shape = (len(rows), x.shape[1])

    def __getitem__(self, key):
        rows, cols = key
        selected = self.rows[rows]
        if len(selected) == self.x.shape[0]:
            block = self.x[:, cols]
            return _dense(block)
        chunks = []
        for section in _blocks(len(selected), self.x.shape[1]):
            block = self.x[selected[section]][:, cols]
            chunks.append(_dense(block))
        return np.vstack(chunks)


def _evaluate(
    predicted,
    reference,
    column,
    control,
    context_column,
    layer,
    *,
    target_column=None,
    stimulated=None,
    ot_max_iterations=None,
    gene_map=None,
):
    from epiagent.utils import osp_response_metrics, pt_response_metrics

    metrics, features = [], []
    with prediction(predicted) as pred:
        labels = reference.obs[column]
        if gene_map:
            labels = labels.astype(object).replace(gene_map)

        def measured(mask):
            data = reference[np.asarray(mask, dtype=bool), pred.var_names]
            x = data.X if layer is None else data.layers[layer]
            return ad.AnnData(sparse.csr_matrix(x), obs=data.obs[[]], var=data.var[[]])

        previous = object()
        for (context, gene), rows in groups(pred, context_column, target_column):
            if context_column and pd.isna(context):
                metrics.append(
                    dict(context=context, target=gene, status="missing_context", predicted_cells=len(rows))
                )
                continue
            if previous != context:
                mask = (
                    reference.obs[context_column].eq(context).fillna(False)
                    if context_column
                    else np.ones(len(labels), bool)
                )
                rest = measured(mask & labels.eq(control).fillna(False))
                if rest.n_obs:
                    base = np.asarray(rest.X.mean(axis=0, dtype=np.float64)).ravel()
                previous = context
            target = gene if target_column else stimulated
            truth = measured(mask & labels.eq(target).fillna(False))
            record = dict(
                context=context,
                target=target,
                predicted_cells=len(rows),
                control_cells=rest.n_obs,
                truth_cells=truth.n_obs,
            )
            if "training_role" in pred.obs:
                record["training_role"] = pred.obs.training_role.iloc[rows[0]]
            if not rest.n_obs or not truth.n_obs:
                metrics.append(dict(record, status="missing_population"))
                continue
            estimate = mean_signal(pred.X, rows)
            actual = np.asarray(truth.X.mean(axis=0, dtype=np.float64)).ravel()
            if target_column:
                indices, scores = _rank_pt_features(rest, truth)
                values, frame = pt_response_metrics(estimate, base, actual, indices, scores)
            else:
                indices, scores = rank_measured_features(rest, truth)
                values, frame = osp_response_metrics(
                    estimate,
                    base,
                    actual,
                    PredictionRows(pred.X, rows),
                    truth.X,
                    indices,
                    scores,
                    ot_max_iterations,
                )
            record.update(status="available")
            record.update(values)
            metrics.append(record)
            frame["ccre"] = pred.var_names[frame.feature_index.to_numpy(dtype=int)]
            features.append(frame.assign(context=context, target=target))
    return dict(
        metrics=pd.json_normalize(metrics),
        features=pd.concat(features, ignore_index=True) if features else pd.DataFrame(columns=["ccre"]),
    )


def evaluate_osp_response(
    predicted,
    reference,
    condition_column,
    *,
    resting_label="resting",
    stimulated_label="stimulated",
    context_column=None,
    layer=None,
    ot_max_iterations=2_000_000,
):
    return _evaluate(
        predicted,
        reference,
        condition_column,
        resting_label,
        context_column,
        layer,
        stimulated=stimulated_label,
        ot_max_iterations=ot_max_iterations,
    )


def evaluate_pt_response(
    predicted,
    reference,
    condition_column,
    control_label,
    *,
    target_column="target_gene",
    context_column=None,
    layer=None,
    gene_map=None,
):
    return _evaluate(
        predicted,
        reference,
        condition_column,
        control_label,
        context_column,
        layer,
        target_column=target_column,
        gene_map=gene_map,
    )
