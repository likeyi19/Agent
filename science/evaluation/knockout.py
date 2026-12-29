import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


def wasserstein(query, observed, ot_max_iterations=2_000_000, group="observed"):
    import ot
    from epiagent.utils import OptimalTransportError, _transport

    cost = ot.dist(
        np.asarray(query, dtype=np.float64), np.asarray(observed, dtype=np.float64), metric="euclidean"
    )
    value, info = _transport(
        ot.emd2, ot.unif(len(query)), ot.unif(len(observed)), cost, ot_max_iterations, None, group, None
    )
    if info["warning"] or not np.isfinite(value):
        raise OptimalTransportError("Exact experimental transport failed: " + str(info["warning"]))
    return float(value)


def analyze_knockout_state_shift(
    query, reference, out_dir, *, k=20, proportion_column="requested", embedding_key="X_reference"
):
    labels = json.loads(query.uns["scenarios_json"])
    root = Path(out_dir)
    import faiss

    vectors = reference.obsm[embedding_key]
    proportions = reference.obs[proportion_column].to_numpy()
    if type(k) is not int or k < 1 or not len(vectors):
        raise ValueError("State scoring requires a positive k and a nonempty reference")
    k = min(k, len(vectors))
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors, dtype=np.float32))
    output = ad.AnnData(obs=query.obs.copy())
    records = []

    def score(key):
        dist, idx = index.search(np.ascontiguousarray(query.obsm[key], dtype=np.float32), k)
        neighbors = pd.DataFrame(
            dict(
                embedding=key,
                cell_id=np.repeat(query.obs_names, idx.shape[1]),
                rank=np.tile(np.arange(1, idx.shape[1] + 1), len(idx)),
                reference_id=reference.obs_names[idx.ravel()],
                squared_l2=dist.ravel(),
            )
        )
        first = key == "X_original"
        neighbors.to_csv(root / "neighbors.csv", index=False, mode="w" if first else "a", header=first)
        return proportions[idx].mean(axis=1)

    before = score("X_original")
    baseline = describe(before)
    for label in labels:
        key = label["embedding"]
        after = score(key)
        delta = after - before
        output.obsm[key] = np.column_stack([before, after, delta])
        table = pd.DataFrame(
            dict(
                cell_id=query.obs_names,
                scenario=label["scenario"],
                random_repeat=label["random_repeat"],
                before=before,
                after=after,
                change=delta,
            )
        )
        table.to_csv(root / "scores.csv", index=False, mode="a" if records else "w", header=not records)
        records.append(dict(**label, before=baseline, after=describe(after), change=describe(delta)))
    output.uns["columns"] = ["before", "after", "change"]
    output.uns["scenarios_json"] = json.dumps(labels)
    output.write_h5ad(root / "state_shift.h5ad")
    pd.json_normalize(records).to_csv(root / "shifts.csv", index=False)


def describe(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        return {"n": 0}
    return dict(
        n=int(values.size),
        mean=float(values.mean()),
        median=float(np.median(values)),
        min=float(values.min()),
        max=float(values.max()),
        sd=float(values.std()),
    )


def evaluate_ccre_knockout(
    query,
    observed,
    condition_column,
    *,
    embedding_key="X_original",
    population_map=None,
    context_column=None,
    ot_max_iterations=2_000_000,
):
    rows = []
    baseline = {}
    labels = json.loads(query.uns["scenarios_json"])
    obs = observed.obs
    values = observed.obsm[embedding_key]
    for label in labels:
        scenario = label["scenario"]
        population = (population_map or {}).get(scenario, scenario)
        matches = obs[condition_column].eq(population).fillna(False).to_numpy(dtype=bool)
        groups = (
            [None]
            if not context_column
            else pd.unique(pd.concat([query.obs[context_column], obs.loc[matches, context_column]]))
        )
        for group in groups:
            left = np.ones(query.n_obs, bool)
            right = matches.copy()
            if context_column:
                left = query.obs[context_column].eq(group).fillna(False).to_numpy(dtype=bool)
                right &= obs[context_column].eq(group).fillna(False).to_numpy(dtype=bool)
            record = dict(
                scenario=scenario,
                random_repeat=label["random_repeat"],
                kind=label["kind"],
                context=group,
                observed_population=population,
                n_query=int(left.sum()),
                n_observed=int(right.sum()),
            )
            if not left.any() or not right.any():
                rows.append(dict(record, status="missing_population"))
                continue
            original = query.obsm["X_original"][left]
            key = population, group
            if key not in baseline:
                baseline[key] = wasserstein(original, values[right], ot_max_iterations)
            before = baseline[key]
            modified = query.obsm[label["embedding"]][left]
            after = (
                before
                if np.array_equal(original, modified)
                else wasserstein(modified, values[right], ot_max_iterations)
            )
            rows.append(dict(record, status="available", before=before, after=after, change=after - before))
    return pd.DataFrame(rows)
