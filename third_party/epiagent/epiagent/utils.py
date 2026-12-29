import time
import numpy as np
import pandas as pd
import scanpy as sc
import ot
import torch
from sklearn.mixture import GaussianMixture
import faiss

def perturbation_go_graph(term_sets, threshold=0.1, k=20):
    """Weighted incoming Jaccard neighbors in the supplied gene order (including self)."""
    sources, targets, weights = [], [], []
    for target, target_terms in enumerate(term_sets):
        incoming = []
        for source, source_terms in enumerate(term_sets):
            union = target_terms | source_terms
            if union:
                similarity = len(target_terms & source_terms) / len(union)
                if similarity > threshold:
                    incoming.append((source, similarity))
        for source, weight in sorted(incoming, key=lambda pair: (-pair[1], pair[0]))[:k + 1]:
            sources.append(source)
            targets.append(target)
            weights.append(weight)
    return [sources, targets], weights


class OptimalTransportError(ValueError):
    """POT did not return an acceptable solution."""


def _transport(solver, a, b, cost, budget, observe, group, total, *, transpose=False):
    """Observe one POT call without retaining its plan or dual variables."""
    if type(budget) is not int or budget < 1:
        raise ValueError("ot_max_iterations must be a positive integer")
    sizes = (len(b), len(a)) if transpose else (len(a), len(b))
    row = dict(group=group, source_cells=sizes[0], target_cells=sizes[1],
               numItermax=budget, success=False, status="running")
    if observe:
        observe(row, total)
    start = time.monotonic()
    try:
        result, info = solver(a, b, cost, numItermax=budget, log=True)
    except Exception as exc:
        row.update(status="failed", warning=str(exc))
        raise
    else:
        code = info.get("result_code")
        row.update(status="warning" if info["warning"] else "completed",
                   success=not info["warning"], warning=info["warning"],
                   result_code=None if code is None else int(code))
        return result, info
    finally:
        row.update(solver_seconds=time.monotonic() - start)
        if observe:
            observe(row, total)


def match_control_cells(embeddings, resting, stimulated, ot_max_iterations=2_000_000,
                        *, observe=None, group="global", total=1):
    """Exact uniform cosine transport; return the maximum-mass target for each control."""
    cost = ot.dist(embeddings[stimulated].astype(np.float64, copy=False),
                   embeddings[resting].astype(np.float64, copy=False), metric="cosine")
    plan, info = _transport(ot.emd, ot.unif(len(stimulated)), ot.unif(len(resting)), cost,
                            ot_max_iterations, observe, group, total, transpose=True)
    if info['warning']:
        raise OptimalTransportError(f"Cosine optimal transport failed: {info['warning']}")
    idx = plan.argmax(axis=0)
    columns = np.arange(len(resting))
    return stimulated[idx], cost[idx, columns], plan[idx, columns]


def generate_adata_for_OSP(adata, 
                           cell_embedding_key="cell_embeddings_zero_shot",
                           perturbation_label="condition",
                           pre_label="resting",
                           post_label="stimulated",
                           cell_type_label="cell_type", ot_max_iterations=2_000_000, *, _observe=None, _pairs=None):
    """Pair reference cells by exact uniform EMD and preserve input and target lineage."""
    obs = adata.obs
    if not adata.obs_names.is_unique or not adata.var_names.is_unique:
        raise ValueError("OSP requires unique observation and feature identities")
    labels = obs[perturbation_label]
    if pre_label == post_label or set(labels) != {pre_label, post_label}:
        raise ValueError("Reference must contain exactly the selected resting and stimulated contrast")
    pre = np.flatnonzero(labels == pre_label)
    post = np.flatnonzero(labels == post_label)
    # Replaying known pairs needs no new encoder pass.
    embeddings = adata.obsm[cell_embedding_key] if _pairs is None else adata.obsm.get(cell_embedding_key)
    if embeddings is not None:
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.detach().cpu().numpy()
        embeddings = np.asarray(embeddings)
        if not np.isfinite(embeddings).all() or (~np.any(embeddings != 0, axis=1)).any():
            raise ValueError("Cosine OT needs finite, nonzero embeddings")
    groups = [(pre, post)]
    if cell_type_label is not None:
        types = obs[cell_type_label]
        resting_types = types.iloc[pre]
        if (resting_types.isna().any() or any(isinstance(v, str) and not v.strip() for v in resting_types)
                or not set(resting_types).issubset(set(types.iloc[post].dropna()))):
            raise ValueError("Each resting cell type needs a stimulated OT target")
        groups = [(pre[types.iloc[pre] == kind], post[types.iloc[post].eq(kind).fillna(False).to_numpy(dtype=bool)])
                  for kind in types.iloc[pre].unique()]

    targets = np.empty(len(obs), dtype=int)
    distances = np.zeros(len(obs))
    masses = np.zeros(len(obs))
    for resting, stimulated in groups:
        group = "global" if cell_type_label is None else str(types.iloc[resting[0]])
        if _pairs is None:
            pairs = match_control_cells(embeddings, resting, stimulated, ot_max_iterations,
                                        observe=_observe, group=group, total=len(groups))
        else:
            pairs = _pairs(resting, stimulated)
        targets[resting], distances[resting], masses[resting] = pairs

    inputs = np.concatenate([post, pre, pre])
    outputs = np.concatenate([post, pre, targets[pre]])
    mapped = np.arange(len(inputs)) >= len(obs)
    # X and predicted sentences both follow the target. Input sentences follow the source.
    rows = obs.iloc[inputs].copy()
    rows['original_cell_id'] = obs.index[inputs]
    rows['matched_cell_id'] = obs.index[outputs]
    rows['original_condition'] = labels.iloc[inputs].to_numpy()
    rows['target_condition'] = labels.iloc[outputs].to_numpy()
    rows[perturbation_label] = rows[perturbation_label].astype(object)
    rows.loc[mapped, perturbation_label] = pre_label + "_mapping_to_" + post_label
    rows['predicted_cell_indices'] = obs['cell_sentences'].iloc[outputs].to_numpy()
    rows['label_for_classification'] = (rows[perturbation_label] == pre_label).astype(int)
    rows['per_enabled'] = mapped
    rows['matching_distance'] = np.where(mapped, distances[inputs], np.nan)
    rows['transport_mass'] = np.where(mapped, masses[inputs], np.nan)
    rows.index = pd.Index(np.arange(len(rows)).astype(str))
    result = sc.AnnData(adata.X[outputs].copy(), obs=rows, var=adata.var.copy(),
                        obsm={} if embeddings is None else {cell_embedding_key: embeddings[inputs]}, uns=adata.uns.copy())
    result.uns['osp_matching_mode'] = 'global' if cell_type_label is None else 'cell_type'
    return result


def _rdi_batch_encoder(batches):
    from sklearn.preprocessing import LabelEncoder
    return LabelEncoder().fit(batches.to_numpy())


def generate_adata_for_RDI(adata, 
                            cell_embedding_key="cell_embeddings_zero_shot",
                            batch_label="dataset", ot_max_iterations=2_000_000, *, _observe=None, _batch_index=None):
    """
    Generates a new AnnData object tailored for the task of reference data integration (RDI). This function processes
    the input adata by performing Optimal Transport (OT) matching between cells from different batches and then constructs 
    a new AnnData object containing integrated cells.

    Detailed Steps:
    1. Add two new columns to the AnnData object: "source" (set to "raw data") and "predicted_cell_sentences"
       (copy of "cell_sentences").
    2. Split the input data based on batch information specified in the "batch_label" column of adata.obs.
    3. Perform OT matching between different batches using cell embeddings.
    4. After performing OT, compute the matching distances, and use Gaussian Mixture Models (GMM) to filter out poor matches.
    5. For the selected cell matches, update the "cell_sentences" and "dataset" columns to simulate the data integration.
    6. Concatenate the matched cells and return a new AnnData object containing the integrated data.

    Parameters:
        adata (AnnData): The input AnnData object containing single-cell data. It must include:
            - adata.obs['cell_sentences']: A column with tokenized cell sentence data.
        cell_embedding_key (str): The key in adata.obsm where the zero-shot cell embeddings are stored 
            (default: "cell_embeddings_zero_shot").
        batch_label (str): The key in adata.obs corresponding to batch labels (default: "dataset").
    
    Returns:
        AnnData: A new AnnData object prepared for reference data integration, with updated observation metadata
                 and simulated cell data based on OT matching.
    
    Raises:
        ValueError: If any of the required fields (e.g., 'cell_sentences' in obs, specified embedding or label keys) 
                    are missing.
    """
    # --- Step 1: Validate required fields ---
    # Check that 'cell_sentences' exists in adata.obs
    if 'cell_sentences' not in adata.obs.columns:
        raise ValueError("The input adata does not contain 'cell_sentences'. "
                         "Please perform data preprocessing using global_TFIDF and tokenization first.")
    
    # Check that the specified cell_embedding_key exists in adata.obsm
    if cell_embedding_key not in adata.obsm.keys():
        raise ValueError(f"The specified cell embedding key '{cell_embedding_key}' was not found in adata.obsm.")
    
    # Check that batch_label exists in adata.obs
    if batch_label not in adata.obs.columns:
        raise ValueError(f"The specified batch label '{batch_label}' was not found in adata.obs.")
    
    from anndata import concat

    batches = adata.obs[batch_label]
    sizes = batches.value_counts()
    sizes = sizes[sizes > 0]
    if batches.isna().any() or len(sizes) < 2 or sizes.min() < 2:
        raise ValueError("RDI requires at least two batches with two or more observations per batch and no missing labels")
    if not adata.obs_names.is_unique:
        raise ValueError("RDI requires unique original cell IDs")
    embeddings = np.asarray(adata.obsm[cell_embedding_key])
    if embeddings.ndim != 2 or not np.isfinite(embeddings).all() or (np.linalg.norm(embeddings, axis=1) == 0).any():
        raise ValueError("RDI cosine matching requires finite nonzero cell embeddings")
    fields = {"source", "predicted_cell_sentences", "original_cell_id", "original_batch",
              "matched_cell_id", "matching_distance", "batch_pair"}
    if fields.intersection(adata.obs):
        raise ValueError("RDI training metadata conflicts with existing observation columns")
    adata = adata.copy()
    adata.obs["source"] = "raw data"
    adata.obs["original_cell_id"] = adata.obs_names
    adata.obs["original_batch"] = batches.copy()
    adata.obs["matched_cell_id"] = ""
    adata.obs["batch_pair"] = ""
    adata.obs["matching_distance"] = np.nan
    adata.obs["predicted_cell_sentences"] = adata.obs["cell_sentences"]
    used_ids = set(adata.obs_names)

    # --- Step 3: Split data into different batches ---
    # Get unique batches from the batch_label column
    unique_batches = batches.unique()
    # Preserve native OT traversal and tie direction while recording model batch IDs.
    batch_ids = (_rdi_batch_encoder(batches).transform(unique_batches) if _batch_index is None
                 else [_batch_index[value] for value in unique_batches])

    # Split the data into separate batches
    batch_adata_list = [adata[adata.obs[batch_label] == batch].copy() for batch in unique_batches]

    # --- Step 4: Perform Optimal Transport (OT) Matching ---
    total_combined_adata = []
    
    # Perform OT matching between each pair of batches
    for i, adata_A in enumerate(batch_adata_list):
        for j, adata_B in enumerate(batch_adata_list):
            if adata_A.n_obs < adata_B.n_obs or (adata_A.n_obs == adata_B.n_obs and i < j):  # Avoid redundant matching, only do once for each pair
                # Extract the cell embeddings for the two batches
                embeddings_A = adata_A.obsm[cell_embedding_key]
                embeddings_B = adata_B.obsm[cell_embedding_key]
                
                # Compute the cost (distance) matrix using cosine distance
                M = ot.dist(embeddings_A, embeddings_B, metric='cosine')
                
                # Define uniform weight distributions for both groups
                weights_A = torch.ones(embeddings_A.shape[0]) / embeddings_A.shape[0]
                weights_B = torch.ones(embeddings_B.shape[0]) / embeddings_B.shape[0]
                
                # Compute the optimal transport plan using Earth Mover's Distance (EMD)
                M_tensor = torch.tensor(M, dtype=torch.float32)
                n = len(unique_batches)
                G, _ = _transport(ot.emd, weights_A, weights_B, M_tensor, ot_max_iterations,
                                  _observe, [str(unique_batches[i]), str(unique_batches[j])], n*(n-1)//2)
                
                # Find the best matches (columns in G corresponding to embeddings_B)
                match_idx = torch.max(G, dim=1)[1].numpy()

                # Calculate the matching distances for further filtering
                matched_distances = np.array([M[i, match_idx[i]] for i in range(len(match_idx))])
                
                # Use Gaussian Mixture Model (GMM) to select better matches based on distance
                gmm = GaussianMixture(n_components=2, random_state=0)
                gmm.fit(matched_distances.reshape(-1, 1))
                labels = gmm.predict(matched_distances.reshape(-1, 1))

                # Select the group with the smaller mean distance
                smaller_mean_index = np.argmin(gmm.means_.flatten())
                selected_indices = np.where(labels == smaller_mean_index)[0]

                # Extract the selected matching cells from both batches
                selected_adata_A = adata_A[selected_indices].copy()
                selected_adata_B = adata_B[match_idx[selected_indices]].copy()

                # Update the 'cell_sentences' and 'dataset' columns after matching
                temp_sentences_A = selected_adata_A.obs['cell_sentences'].copy()
                selected_adata_A.obs['cell_sentences'] = selected_adata_B.obs['cell_sentences'].tolist()
                selected_adata_B.obs['cell_sentences'] = temp_sentences_A.tolist()

                pair = f"{batch_ids[i]}/{batch_ids[j]}"
                for side, rows, counterparts in (("A", selected_adata_A, selected_adata_B),
                                                 ("B", selected_adata_B, selected_adata_A)):
                    rows.obs[batch_label] = counterparts.obs["original_batch"].tolist()
                    rows.obs["matched_cell_id"] = counterparts.obs["original_cell_id"].tolist()
                    rows.obs["batch_pair"] = pair
                    rows.obs["matching_distance"] = matched_distances[selected_indices]
                    rows.obs["source"] = "simulated data"
                    ids = []
                    for index in selected_indices:
                        uid = f"rdi/{pair}/{index}/{side}"
                        while uid in used_ids:
                            uid += "_"
                        ids.append(uid)
                        used_ids.add(uid)
                    rows.obs_names = ids
                    total_combined_adata.append(rows)

    return concat([adata, *total_combined_adata], merge="same", uns_merge="same")


def label_transfer_for_QDM(integrated_adata, 
                           embedding_key='cell_embeddings_fine_tuned_BC', 
                           k=20, 
                           source_key='type', 
                           source_values=['reference data', 'query data'],
                           cell_type_key='cell_type',
                           return_neighbor_details=False):
    """
    Transfers labels from reference data to query data using FAISS-based nearest neighbor search,
    for the task of query data mapping (QDM) in reference data integration.
    
    The function splits the integrated AnnData object into reference and query subsets based on the 
    specified `source_key` (e.g., 'type') and its values (e.g., ['reference data', 'query data']).
    It then extracts embeddings from the specified `embedding_key` and computes two sets of nearest neighbors:
    one based on Euclidean (L2) distances and another based on cosine similarity. For each query cell, the label 
    of the most common cell type (from `cell_type_key` in `obs`) among its K nearest neighbors is assigned as 
    the predicted label.
    
    Args:
        integrated_adata (AnnData): The integrated AnnData object containing both reference and query cells.
        embedding_key (str): The key in `obsm` where the cell embeddings are stored (default: 'cell_embeddings_fine_tuned_BC').
        k (int): The number of nearest neighbors to use for label transfer (default: 20).
        source_key (str): The key in `obs` that indicates the data source (e.g., 'type') (default: 'type').
        source_values (list of str): A list of two strings indicating the labels for reference and query data 
            respectively (default: ['reference data', 'query data']).
        cell_type_key (str): The key in `obs` where the true cell type labels are stored (default: 'cell_type').
    
        return_neighbor_details (bool): Save ordered reference IDs, labels (if available),
            zero-based indices and scores in uns['epiagent_qdm_neighbors']. Set cell_type_key=None
            to perform both searches without transferring labels.

    Returns:
        query_data (AnnData): The query subset of the integrated data with two new columns in `obs`:
            - 'predicted_label_L2_k{k}': Predicted cell type label based on Euclidean (L2) nearest neighbors.
            - 'predicted_label_cosine_k{k}': Predicted cell type label based on cosine similarity nearest neighbors.
    """
    if (source_key not in integrated_adata.obs or not isinstance(source_values, (tuple, list))
            or len(source_values) != 2 or source_values[0] == source_values[1]):
        raise ValueError('Select distinct reference and query source values and a source column')
    source = integrated_adata.obs[source_key]
    reference_data = integrated_adata[source == source_values[0]]
    query_data = integrated_adata[source == source_values[1]].copy()
    for subset in (reference_data, query_data):
        if not subset.n_obs or not subset.obs_names.is_unique or not all(subset.obs_names):
            raise ValueError('Reference and query each require nonempty, unique cell identities')
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k <= reference_data.n_obs:
        raise ValueError(f'k must be an integer between 1 and {reference_data.n_obs}, inclusive')
    if embedding_key not in integrated_adata.obsm:
        raise ValueError('Selected embedding column is missing')
    reference_embedding, query_embedding = (
        np.array(subset.obsm[embedding_key], dtype=np.float32, order='C', copy=True)
        for subset in (reference_data, query_data))
    for embedding in (reference_embedding, query_embedding):
        if embedding.ndim != 2 or not embedding.shape[1] or not np.isfinite(embedding).all():
            raise ValueError('QDM requires finite two-dimensional embeddings')
        norms = np.linalg.norm(embedding, axis=1)
        if not np.isfinite(norms).all() or (norms == 0).any():
            raise ValueError('Cosine search requires finite nonzero vector norms')
    if cell_type_key is not None:
        if cell_type_key not in reference_data.obs:
            raise ValueError('Selected reference label column is missing')
        labels = reference_data.obs[cell_type_key]
        if labels.isna().any() or any(isinstance(v, str) and not v.strip() for v in labels):
            raise ValueError('Reference labels are incomplete. Use cell_type_key=None for mapping only.')

    index_l2 = faiss.IndexFlatL2(reference_embedding.shape[1])
    index_l2.add(reference_embedding)
    distances_l2, indices_l2 = index_l2.search(query_embedding, int(k))
    faiss.normalize_L2(reference_embedding)
    faiss.normalize_L2(query_embedding)
    index_cosine = faiss.IndexFlatIP(reference_embedding.shape[1])
    index_cosine.add(reference_embedding)
    similarities, indices_cosine = index_cosine.search(query_embedding, int(k))

    for metric, indices, scores in (('L2', indices_l2, distances_l2),
                                    ('cosine', indices_cosine, similarities)):
        if (indices < 0).any() or not np.isfinite(scores).all():
            raise ValueError('FAISS returned invalid neighbors or scores')
        if cell_type_key is not None:
            query_data.obs[f'predicted_label_{metric}_k{k}'] = [
                pd.Series(labels.values[neighbors]).mode()[0] for neighbors in indices]
    if return_neighbor_details:
        query_data.uns['epiagent_qdm_neighbors'] = dict(
            reference_cell_ids=reference_data.obs_names.to_numpy(dtype=str),
            indices_l2=indices_l2, squared_l2_distance=distances_l2,
            indices_cosine=indices_cosine, cosine_similarity=similarities)
        if cell_type_key is not None:
            query_data.uns['epiagent_qdm_neighbors']['reference_labels'] = labels.to_numpy()
    return query_data


def osp_response_metrics(predicted_mean, resting_mean, stimulated_mean, predictions,
                         stimulated, indices, scores, ot_max_iterations=2_000_000, *, _observe=None):
    """Evaluate unpaired held-out stimulated cells using Figure 3's fitted mean R² and OT."""
    from sklearn.linear_model import LinearRegression

    def fitted_r2(x, y):
        if np.ptp(y) == 0:
            return None
        return float(LinearRegression().fit(x[:, None], y).score(x[:, None], y))

    metrics = dict(status='available', r2_all=fitted_r2(predicted_mean, stimulated_mean), n_features=len(predicted_mean),
                   predicted_cells=predictions.shape[0], truth_cells=stimulated.shape[0])
    delta = predicted_mean - resting_mean
    observed_delta = stimulated_mean - resting_mean
    signed = np.argsort(-scores, kind='stable')
    up = indices[signed[(scores[signed] > 0) & (observed_delta[indices[signed]] > 0)]]
    down_order = np.argsort(scores, kind='stable')
    down = indices[down_order[(scores[down_order] < 0) & (observed_delta[indices[down_order]] < 0)]]
    metrics['direction_accuracy'] = {}
    for n in (100, 200, 500, 1000, 2000):
        if min(len(up), len(down)) >= n:
            metrics['direction_accuracy'][str(n)] = dict(up=float(np.mean(delta[up[:n]] > 0)),
                                                         down=float(np.mean(delta[down[:n]] < 0)))
        else:
            metrics['direction_accuracy'][str(n)] = dict(unavailable='Insufficient directional DA features')
    ranked = indices[np.argsort(-np.abs(scores), kind='stable')]
    top = ranked[observed_delta[ranked] != 0][:1000]
    if len(top) == 1000:
        metrics['r2_top1000'] = fitted_r2(predicted_mean[top], stimulated_mean[top])
        ordered = np.sort(top)
        cost = ot.dist(np.asarray(predictions[:, ordered], dtype=np.float64),
                       stimulated[:, ordered].toarray().astype(np.float64), metric='euclidean')
        distance, info = _transport(ot.emd2, ot.unif(len(cost)), ot.unif(cost.shape[1]), cost,
                                    ot_max_iterations, _observe, "OSP top 1000", 1)
        if info['warning']:
            raise OptimalTransportError(f"OSP Wasserstein calculation failed: {info['warning']}")
        metrics['wasserstein_top1000'] = float(distance)
    else:
        metrics['top1000_unavailable'] = 'Fewer than 1000 ranked differential features'
    if len(scores):
        metrics['da_method'] = 'epiScanpy tl.rank_features, native t-test, stimulated versus resting'
    else:
        metrics['da_unavailable'] = 'Insufficient measured cells or observed features for DA'
    chosen = np.unique(np.concatenate([up[:2000], down[:2000], top]))
    frame = pd.DataFrame(dict(feature_index=chosen, observed_change=observed_delta[chosen],
                              predicted_change=delta[chosen], top1000=np.isin(chosen, top)))
    frame['da_score'] = pd.Series(scores, index=indices).reindex(chosen).to_numpy()
    return metrics, frame


TOP_COUNTS = (100, 200, 500, 1000, 2000)


def _pt_pearson(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def pt_response_metrics(prediction, control, observed, indices, scores):
    """Select by measured Scanpy results or explicitly supplied signed DA scores."""
    prediction, control, observed = [np.asarray(v, dtype=np.float64) for v in (prediction, control, observed)]
    if (prediction.ndim != 1 or not prediction.size or control.shape != prediction.shape or
            observed.shape != prediction.shape or not all(np.isfinite(v).all() for v in (prediction, control, observed))):
        raise ValueError('Select three finite population means on the same ordered decoder axis')
    indices = np.asarray(indices)
    wilcoxon = isinstance(scores, pd.DataFrame)
    weights = np.asarray(scores['scores'] if wilcoxon else scores, dtype=np.float64)
    if (indices.ndim != 1 or weights.shape != indices.shape or
            (indices.size and (not np.issubdtype(indices.dtype, np.integer) or
            indices.min() < 0 or indices.max() >= prediction.size or len(np.unique(indices)) != len(indices)))):
        raise ValueError('Each measured DA score requires one distinct valid decoder feature index')
    indices = indices.astype(np.intp, copy=False)
    observed_change = observed - control
    predicted_change = prediction - control
    if wilcoxon:
        ranked = scores.set_axis(indices, copy=False).sort_values('pvals_adj')
        top = ranked.index[:1000].to_numpy()
        up = ranked[ranked.logfoldchanges > 0].sort_values('pvals_adj').index
        down = ranked[ranked.logfoldchanges < 0].sort_values('pvals_adj').index
    else:
        # Native Functions callers can supply a vector of signed scores directly.
        selected = (np.isfinite(weights) & (weights != 0) &
                    (np.sign(weights) == np.sign(observed_change[indices])))
        idx = indices[selected]
        ordered = idx[np.lexsort((idx, -np.abs(weights[selected])))]
        top = ordered[:1000]
        up = ordered[observed_change[ordered] > 0]
        down = ordered[observed_change[ordered] < 0]
    metrics = dict(pearson_all=_pt_pearson(prediction, observed),
                   control_pearson_all=_pt_pearson(control, observed),
                   top_da_features=len(top), pearson_available_da=_pt_pearson(prediction[top], observed[top]),
                   pearson_top1000=_pt_pearson(prediction[top], observed[top]) if len(top) == 1000 else None,
                   control_pearson_top1000=_pt_pearson(control[top], observed[top]) if len(top) == 1000 else None)
    direction = {}
    for n in TOP_COUNTS:
        entry = {}
        correct = total = 0
        for name, features, sign in [('up', up, 1), ('down', down, -1)]:
            chosen = features[:n]
            hits = int((sign * predicted_change[chosen] > 0).sum())
            entry[name] = dict(count=len(chosen), correct=hits,
                               accuracy=hits / len(chosen) if len(chosen) else None)
            correct += hits
            total += len(chosen)
        entry['combined'] = correct / total if total else None
        entry['complete'] = len(up) >= n and len(down) >= n
        direction[str(n)] = entry
    metrics['direction_accuracy'] = direction
    chosen = np.unique(np.concatenate([top, up[:2000], down[:2000]]))
    changes = pd.DataFrame(dict(feature_index=chosen, measured_mean=observed[chosen],
        predicted_mean=prediction[chosen], control_mean=control[chosen],
        measured_change=observed_change[chosen], predicted_change=predicted_change[chosen],
        top1000=np.isin(chosen, top)))
    if wilcoxon:
        # Preserve the notebook's tie order for audits of the exported subset.
        changes[['da_score', 'pvals_adj', 'logfoldchanges']] = ranked.loc[
            chosen, ['scores', 'pvals_adj', 'logfoldchanges']].to_numpy()
        changes['da_rank'] = ranked.index.get_indexer(chosen) + 1
        changes['direction_rank'] = np.maximum(up.get_indexer(chosen), down.get_indexer(chosen)) + 1
    else:
        changes['da_score'] = pd.Series(weights, index=indices).loc[chosen].to_numpy()
    return metrics, changes
