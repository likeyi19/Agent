import numpy as np
import pandas as pd
from scipy import sparse
from anndata import AnnData


def tokenization(adata: AnnData, num_cCREs=1355445):
    """
    Tokenization function for an AnnData object.

    This function performs several checks and processes the AnnData object to generate tokenized cell sentences
    based on cCRE indices and stores them in `adata.obs['cell_sentences']`.

    Args:
        adata (AnnData): Input AnnData object.

    Raises:
        ValueError: If feature dimensions are incorrect.
        ValueError: If features are not continuous (TF-IDF not applied).
        ValueError: If `adata.X` is not in the expected sparse matrix format.
    """
    # Step 1: Check the number of features in adata.X
    if adata.shape[1] != num_cCREs:
        raise ValueError(f"Feature dimensions are not {num_cCREs}. Please ensure you are using EpiAgent-required cCREs.")

    # Step 2: Check if the data is continuous (TF-IDF applied)
    if not np.issubdtype(adata.X.dtype, np.floating):
        raise ValueError("Feature values are not continuous. Please apply the global_TFIDF function before tokenization.")

    # Step 3: Check if 'cell_sentences' already exists in adata.obs
    if 'cell_sentences' in adata.obs.columns:
        print("Warning: 'cell_sentences' column already exists in adata.obs. The existing column will be overwritten.")

    matrix = adata.X
    is_sparse = sparse.issparse(matrix)
    if is_sparse:
        matrix = matrix.tocsr()
    cell_sentences = []
    for i in range(adata.n_obs):
        if is_sparse:
            start, end = matrix.indptr[i:i+2]
            columns, values = matrix.indices[start:end], matrix.data[start:end]
            if not matrix.has_canonical_format:
                # Match dense accumulation order and ascending feature IDs before sorting ties.
                columns, inverse = np.unique(columns, return_inverse=True)
                summed = np.zeros(len(columns), dtype=values.dtype)
                np.add.at(summed, inverse, values)
                values = summed
            nonzero = np.flatnonzero(values)
            columns, values = columns[nonzero], values[nonzero]
        else:
            row = np.asarray(matrix[i]).reshape(-1)
            columns = np.flatnonzero(row)
            values = row[columns]
        ranked = columns[np.argsort(-values)] + 4
        cell_sentences.append("[" + ",".join(map(str, ranked)) + "]")

    adata.obs['cell_sentences'] = pd.Series(cell_sentences, index=adata.obs.index)
    print("Tokenization complete: 'cell_sentences' column added to adata.obs.")
