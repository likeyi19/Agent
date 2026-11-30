"""File-based scientific tool for validated EpiZoo cell embeddings."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Literal, TypedDict

import anndata as ad
import numpy as np

from agent.tools.models import epizoo as epizoo_backend


class EpiZooEmbeddingToolResult(TypedDict):
    """Lightweight, JSON-serializable result for an EpiZoo embedding run."""

    target_model_provenance: dict[str, object]
    analysis_path: str
    analysis_sha256: str
    status: Literal["success"]
    input_path: str
    embedding_path: str
    cell_ids_path: str
    n_cells: int
    embedding_dim: int
    embedding_dtype: str
    finite: bool
    cell_order_preserved: bool
    backend: str
    species: str
    checkpoint_path: str
    device: str


def _resolve_output_dir(output_dir: str | Path) -> Path:
    if not isinstance(output_dir, (str, Path)):
        raise TypeError("`output_dir` must be a string or pathlib.Path.")

    resolved = Path(output_dir).expanduser().resolve()
    if resolved.exists() and not resolved.is_dir():
        raise ValueError(f"EpiZoo output path is not a directory: {resolved}")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _artifact_paths(input_path: Path, output_dir: Path) -> tuple[Path, Path]:
    stem = input_path.stem
    return (
        output_dir / f"{stem}.epizoo_embeddings.npy",
        output_dir / f"{stem}.epizoo_obs_names.txt",
    )


def _ensure_outputs_available(
    embedding_path: Path, cell_ids_path: Path, *, overwrite: bool
) -> None:
    existing = [path for path in (embedding_path, cell_ids_path) if path.exists()]
    if existing and not overwrite:
        shown = ", ".join(str(path) for path in existing)
        raise FileExistsError(
            f"EpiZoo output artifact already exists: {shown}. "
            "Use overwrite=True to replace existing artifacts."
        )


def _all_finite(embeddings: np.ndarray, rows_per_chunk: int = 8192) -> bool:
    for start in range(0, embeddings.shape[0], rows_per_chunk):
        if not np.isfinite(embeddings[start : start + rows_per_chunk]).all():
            return False
    return True


def _validate_backend_result(
    embeddings: np.ndarray,
    result_obs_names: tuple[str, ...],
    input_obs_names: tuple[str, ...],
) -> tuple[bool, bool]:
    if embeddings.ndim != 2:
        raise RuntimeError(
            f"EpiZoo returned a {embeddings.ndim}-dimensional embedding array; "
            "expected a 2-dimensional [cells, embedding_dim] array."
        )
    if embeddings.shape[0] != len(input_obs_names):
        raise RuntimeError(
            f"EpiZoo returned {embeddings.shape[0]} embedding rows for "
            f"{len(input_obs_names)} input cells."
        )

    expected_dim = int(epizoo_backend.MODEL_CONFIG["emb_dim"])
    if embeddings.shape[1] != expected_dim:
        raise RuntimeError(
            f"EpiZoo returned embedding dimension {embeddings.shape[1]}; "
            f"expected {expected_dim}."
        )
    if embeddings.dtype != np.dtype(np.float32):
        raise RuntimeError(
            f"EpiZoo returned embedding dtype {embeddings.dtype}; expected float32."
        )

    order_preserved = result_obs_names == input_obs_names
    if not order_preserved:
        raise RuntimeError(
            "EpiZoo output cell identifiers do not exactly match the input cell order."
        )

    finite = _all_finite(embeddings)
    if not finite:
        raise RuntimeError("EpiZoo returned non-finite cell embeddings.")
    return finite, order_preserved


def _validate_cell_ids_for_text(cell_ids: tuple[str, ...]) -> None:
    invalid = [cell_id for cell_id in cell_ids if "\n" in cell_id or "\r" in cell_id]
    if invalid:
        raise ValueError(
            "Cell identifiers containing newline characters cannot be written to the "
            "one-cell-per-line sidecar artifact."
        )


def _write_artifacts(
    embeddings: np.ndarray,
    cell_ids: tuple[str, ...],
    embedding_path: Path,
    cell_ids_path: Path,
    *,
    overwrite: bool,
) -> None:
    embedding_temp: Path | None = None
    cell_ids_temp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=embedding_path.parent,
            prefix=f".{embedding_path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            embedding_temp = Path(handle.name)
            np.save(handle, embeddings, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=cell_ids_path.parent,
            prefix=f".{cell_ids_path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            cell_ids_temp = Path(handle.name)
            for cell_id in cell_ids:
                handle.write(cell_id)
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())

        _ensure_outputs_available(
            embedding_path, cell_ids_path, overwrite=overwrite
        )
        os.replace(cell_ids_temp, cell_ids_path)
        cell_ids_temp = None
        os.replace(embedding_temp, embedding_path)
        embedding_temp = None
    finally:
        if embedding_temp is not None:
            embedding_temp.unlink(missing_ok=True)
        if cell_ids_temp is not None:
            cell_ids_temp.unlink(missing_ok=True)


def epizoo_embed_cells(
    input_path, output_dir, *, species, target_model_manifest_path, target_model_manifest_sha256,
    assembly=None, matrix_semantics=None, target_model_source_run_id=None,
    target_model_source_step_id=None, device="cuda:0", overwrite=False,
):
    """Extract embeddings from a qualified EpiZoo target-species model."""
    from agent.tools.models.epizoo_target_inference import embed_target
    from agent.tools.data.regulatory_feature_reference import validate_species
    identity = validate_species(dict(species))
    result = embed_target(input_path, output_dir, species=identity.scientific_name,
        taxonomy_id=identity.taxonomy_id, assembly=assembly, matrix_semantics=matrix_semantics,
        target_model_manifest_path=target_model_manifest_path,
        target_model_manifest_sha256=target_model_manifest_sha256,
        target_model_source_run_id=target_model_source_run_id,
        target_model_source_step_id=target_model_source_step_id, device=device, overwrite=overwrite)
    return _publish_compact_embedding(result, overwrite=overwrite)


def _publish_compact_embedding(result, *, overwrite, obs=None):
    """Pin a compact download of the already computed values and ordered cells.

    This adds no inference, preprocessing, graph or reusable execution authority.
    The normal verifier independently checks conservation against both artifacts.
    """
    import pandas as pd
    from .embedding_analysis import _atomic_write_h5ad, _analysis_digest, _load_embeddings, _load_cell_ids
    values = _load_embeddings(Path(result['embedding_path']))
    ids = _load_cell_ids(Path(result['cell_ids_path']))
    path = Path(result['embedding_path']).with_suffix('.h5ad')
    if obs is None:
        obs = pd.DataFrame(index=ids)
    if tuple(obs.index) != ids:
        raise ValueError('Observation metadata differs from ordered embedding cells')
    data = ad.AnnData(obs=obs.copy(), obsm={'X_epizoo': np.asarray(values)})
    def validate(written):
        if tuple(written.obs_names) != ids or not np.array_equal(written.obsm['X_epizoo'], values):
            raise ValueError('Embedding export changed its source values or cells.')
    _atomic_write_h5ad(data, path, overwrite=overwrite, validator=validate)
    return dict(result, analysis_path=str(path), analysis_sha256=_analysis_digest(path))


__all__ = ["EpiZooEmbeddingToolResult", "epizoo_embed_cells"]


DATASET_PROPERTIES = dict(format='h5ad',x=False,scanpy_auto_rep=False,scanpy_x_rep=False,fragment_storage=False,paired_fragments=False,native_values=False,
    representations=('X_epizoo',),produced_representation='X_epizoo',preserves_counts=False,**{'obsm.X_epizoo':True})


def scientific_contract(arguments):
    from agent.orchestration.scientific_inputs import ScientificContract
    return ScientificContract(inputs={'dataset':{'x':True}},outputs={'dataset':DATASET_PROPERTIES})
