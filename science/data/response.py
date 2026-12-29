"""将实测与预测表示对齐到同一观测表，不展开预测信号。"""

import anndata as ad
import numpy as np
import pandas as pd


def combine_response_embeddings(
    predicted,
    *,
    measured=None,
    measured_key="X_epiagent",
    condition_column=None,
    control_label=None,
    prediction_key=None,
    control_key=None,
    umap_options=None,
):
    from science.evaluation.response import prediction

    with prediction(predicted) as data:
        pt = "X_epiagent_pt" in data.obsm
        ids = pd.Index(data.obs.get("query_cell_id", data.obs_names))
        first = ~ids.duplicated()
        baseline = control_label or data.uns.get("resting_label", data.uns.get("control_label", "control"))
        targets = data.obs["target_gene"] if pt else data.uns.get("stimulated_label", "stimulated")
        obs = data.obs.assign(source_cell=ids)
        inputs = (
            obs.loc[first].drop(columns=["target_gene", "target_hgnc_id", "training_role"], errors="ignore")
            if pt
            else obs.loc[first]
        )
        frames = [
            inputs.assign(state="Input", condition=baseline),
            obs.assign(state="Prediction", condition=targets),
        ]
        vectors = [
            data.obsm[control_key or ("X_epiagent_control" if pt else "X_epiagent_resting")][first],
            data.obsm[prediction_key or ("X_epiagent_pt" if pt else "X_epiagent_osp")],
        ]
        if measured is not None:
            frames.append(
                measured.obs.assign(
                    state="Measured",
                    source_cell=measured.obs_names,
                    condition=measured.obs[condition_column] if condition_column else "measured",
                )
            )
            vectors.append(measured.obsm[measured_key])
        table = pd.concat(frames, ignore_index=True)
        table.index = table.index.astype(str)
        result = ad.AnnData(obs=table, obsm={"X_epiagent_response": np.vstack(vectors)})
    if umap_options is not None:
        from umap import UMAP

        options = dict(n_neighbors=min(15, result.n_obs - 1), init="random", random_state=0, n_jobs=1)
        options.update(umap_options)
        result.obsm["X_umap"] = UMAP(**options).fit_transform(result.obsm["X_epiagent_response"])
    return result
