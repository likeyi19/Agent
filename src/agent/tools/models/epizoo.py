"""Validated EpiZoo cell-embedding wrapper.

This module orchestrates EpiZoo's existing preprocessing and inference APIs. It
does not reimplement the backend's scientific transformations or model logic.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from importlib import import_module, metadata as importlib_metadata
from io import BytesIO
import os
from pathlib import Path
import stat
import tempfile
from types import MappingProxyType
from typing import Any, Iterator, Literal, Mapping

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch.utils.data import DataLoader


def _configured_path(value: str | Path | None, variable: str) -> Path:
    if value is None:
        value = os.environ.get(variable)
        if value is None or not value.strip():
            raise ValueError(f"Configure {variable} or supply the EpiZoo location explicitly.")
    return Path(value).expanduser().resolve()


def resolve_checkpoint_path(value: str | Path | None = None) -> Path:
    """Resolve one explicit checkpoint location without searching other roots."""
    return _configured_path(value, "AGENT_EPIZOO_CHECKPOINT")


def resolve_resources_dir(value: str | Path | None = None) -> Path:
    """Resolve the configured frequency/vocabulary directory at consumption."""
    return _configured_path(value, "AGENT_EPIZOO_RESOURCES_DIR")


MODEL_CONFIG: Mapping[str, Any] = MappingProxyType({
    "vocab_size": 1_514_484,
    "human_vocab_size": 700_460,
    "mouse_vocab_size": 814_020,
    "emb_dim": 512,
    "max_rank": 8192,
    "num_layers": 30,
    "num_heads": 8,
    "use_moe": True,
    "num_experts": 4,
    "top_k": 2,
})


@dataclass(frozen=True)
class _SpeciesConfig:
    name: str
    species_id: int
    raw_dimension: int
    retained_ccres: int
    cell_number: int
    species_offset: int
    frequency_filename: str
    filter_filename: str

    @property
    def token_min(self) -> int:
        return 4 + self.species_offset


HUMAN_CONFIG = _SpeciesConfig(
    name="human",
    species_id=0,
    raw_dimension=1_355_445,
    retained_ccres=700_460,
    cell_number=8_200_000,
    species_offset=0,
    frequency_filename="cCRE_frequencies_human.npy",
    filter_filename="cCRE_filter_idx_human.csv",
)
MOUSE_CONFIG = _SpeciesConfig(
    name="mouse",
    species_id=1,
    raw_dimension=1_341_077,
    retained_ccres=814_020,
    cell_number=12_500_000,
    species_offset=700_460,
    frequency_filename="cCRE_frequencies_mouse.npy",
    filter_filename="cCRE_filter_idx_mouse.csv",
)

_SPECIES_BY_NAME = {"human": HUMAN_CONFIG, "mouse": MOUSE_CONFIG}
_SPECIES_BY_ID = {0: HUMAN_CONFIG, 1: MOUSE_CONFIG}


@dataclass(frozen=True)
class EpiZooEmbeddingResult:
    """Cell embeddings and the information required to reproduce them."""

    embeddings: np.ndarray
    obs_names: tuple[str, ...]
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class _Resources:
    frequencies: np.ndarray
    filter_indices: np.ndarray
    retained_names: np.ndarray
    frequency_path: Path
    filter_path: Path
    frequency_sha256: str
    filter_sha256: str


@dataclass(frozen=True)
class _EpiZooBackend:
    InferenceCellDataset: Any
    inference_collate_fn: Any
    extract_cell_embeddings: Any


@lru_cache(maxsize=1)
def _get_backend() -> _EpiZooBackend:
    """Import EpiZoo lazily so validation-only callers do not initialize CUDA."""

    try:
        datasets = import_module("epizoo.data.datasets")
        embeddings = import_module("epizoo.inference.embeddings")
    except Exception as exc:  # pragma: no cover - exact backend error is environment-specific
        raise RuntimeError(
            "Unable to import the EpiZoo core modules. Run this operation in the "
            "validated EpiZoo environment with a visible CUDA device and compatible "
            "PyTorch/FlashAttention versions."
        ) from exc

    return _EpiZooBackend(
        InferenceCellDataset=datasets.InferenceCellDataset,
        inference_collate_fn=datasets.inference_collate_fn,
        extract_cell_embeddings=embeddings.extract_cell_embeddings,
    )


def _normalize_species(species: Literal["human", "mouse", 0, 1]) -> _SpeciesConfig:
    if isinstance(species, str):
        normalized = species.strip().lower()
        if normalized in _SPECIES_BY_NAME:
            return _SPECIES_BY_NAME[normalized]
    elif not isinstance(species, (bool, np.bool_)) and isinstance(
        species, (int, np.integer)
    ):
        species_id = int(species)
        if species_id in _SPECIES_BY_ID:
            return _SPECIES_BY_ID[species_id]

    raise ValueError("`species` must be 'human', 'mouse', 0, or 1.")


def _resolve_device(device: str | torch.device) -> torch.device:
    try:
        resolved = torch.device(device)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"Invalid PyTorch device: {device!r}.") from exc

    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device {resolved} was requested but CUDA is not available in this runtime."
        )
    return resolved


class EpiZooResourceChangedError(ValueError):
    """A resource changed while its scientific content was being consumed."""

    def __init__(self) -> None:
        super().__init__("EpiZoo resource changed during scientific consumption.")


def _resource_file_snapshot(path: Path) -> tuple[int, ...]:
    """Capture target and final symlink identity on the trusted local filesystem."""
    try:
        target, locator = path.stat(), path.lstat()
    except OSError as exc:
        raise EpiZooResourceChangedError() from exc
    if not stat.S_ISREG(target.st_mode):
        raise EpiZooResourceChangedError()
    return tuple(
        value
        for record in (target, locator)
        for value in (record.st_dev, record.st_ino, record.st_size,
                      record.st_mtime_ns, record.st_ctime_ns)
    )


def _check_resource_snapshot(path: Path, expected: tuple[int, ...]) -> None:
    if _resource_file_snapshot(path) != expected:
        raise EpiZooResourceChangedError()


@contextmanager
def _checkpoint_bytes_snapshot(path: Path) -> Iterator[tuple[Path, str]]:
    """Hash exactly the private bytes consumed by mmap checkpoint loading."""
    digest = sha256()
    with tempfile.TemporaryDirectory(prefix="agent-epizoo-checkpoint-") as private_directory:
        with tempfile.NamedTemporaryFile(dir=private_directory, suffix=".pth") as snapshot:
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                    snapshot.write(chunk)
                    digest.update(chunk)
            snapshot.flush()
            yield Path(snapshot.name), digest.hexdigest()


def _add_fixed_loss_buffers(state, cfg, *, continuous=False):
    """Supply only deterministic native BCE buffers omitted by some exports."""
    added = []
    for name in ('cca',) if continuous else ('cca', 'signal'):
        key = name + '_loss_fn.pos_weight'
        value = getattr(cfg, name + '_pos_weight')
        if value is None:
            continue
        if key not in state:
            state[key] = torch.tensor(float(value), dtype=torch.float32)
            added.append(key)
        elif state[key].item() != torch.tensor(value, dtype=state[key].dtype).item():
            raise ValueError(f'Checkpoint buffer {key!r} differs from EpiZooConfig.')
    return tuple(added)


def check_vocabulary(model, species):
    """The managed tokenizer fixes the branch offset and ordered decoder axis."""
    cfg = model.cfg
    sizes = getattr(model, '_agent_vocab_sizes', vars(cfg).items())
    check_token_space(species, sizes, cfg.vocab_size, cfg.pad_token_id)


def check_token_space(species, sizes, vocab_size, pad_token_id=0):
    branch = _normalize_species(species)
    expected = {branch.name + '_vocab_size': branch.retained_ccres}
    if branch.species_offset:
        expected['human_vocab_size'] = branch.species_offset
    if (pad_token_id != 0 or vocab_size < branch.token_min + branch.retained_ccres
            or any(key in expected and size != expected[key] for key, size in sizes)):
        raise ValueError('EpiZoo token or decoder dimensions differ from the selected vocabulary.')


def _validate_loaded_model(model, species):
    if not getattr(model, "_agent_checkpoint_validated", False):
        raise ValueError(
            "`model` must be created by agent.tools.models.epizoo.load_model() "
            "so strict checkpoint compatibility is guaranteed."
        )
    check_vocabulary(model, species)


def _apply_lora(model, state, lora):
    from epizoo.models.lora import apply_lora_to_embedding, apply_lora_to_transformer, apply_lora_to_decoder
    from epizoo.train.finetune import LoRAConfig

    if not isinstance(lora, LoRAConfig):
        inferred = {}
        for key, tensor in state.items():
            if key.endswith('.lora_A'):
                group = {'encoder': 'transformer', 'signal_decoder': 'decoder'}.get(key.split('.')[0], 'embedding')
                inferred['use_'+group] = True
                inferred['r'] = tensor.shape[1 if group == 'embedding' else 0]
        if not inferred and not lora:
            return
        lora = LoRAConfig(**(inferred | (lora or {})))
    options = dict(r=lora.r, alpha=lora.alpha, dropout=lora.dropout)
    if lora.use_embedding:
        apply_lora_to_embedding(model, **options)
    if lora.use_transformer:
        model.encoder = apply_lora_to_transformer(model.encoder, **options)
    if lora.use_decoder:
        model.signal_decoder = apply_lora_to_decoder(model.signal_decoder, **options)
        _expose_decoder_dimensions(model)
    model._agent_native_lora = vars(lora)


def _restore_model(state, architecture, config, lora, from_backbone, num_classes, num_cancer_types):
    from .weights import classifier_transfer, decoder_sizes, zoo_config, native_config
    from epizoo.models.epizoo import EpiZoo, EpiZooConfig, init_weights
    from epizoo.models.epizoo_anno import EpiZooAnno, EpiZooAnnoConfig
    from epizoo.models.epizoo_cancer import EpiZooCancer, EpiZooCancerConfig
    from epizoo.models.epizoo_di import EpiZooDI

    annotation = architecture == 'EpiZooAnno'
    continuous = architecture == 'EpiZooDI'
    cancer = architecture == 'EpiZooCancer'
    if annotation:
        from_backbone = classifier_transfer(state, from_backbone)
    # Annotation drops the decoders. Preserve their boundaries for managed tokenization.
    sizes = tuple(decoder_sizes(state)) if annotation and from_backbone else ()
    if annotation and from_backbone:
        state = {k: v for k, v in state.items() if k.startswith(('ccre_emb.', 'seq_emb.', 'rank_emb.', 'encoder.'))}
        if lora:
            lora = dict(lora if isinstance(lora, dict) else vars(lora), use_decoder=False)
    if continuous and from_backbone:
        state.pop('signal_loss_fn.pos_weight', None)
    options = zoo_config(state, config)
    if annotation:
        factory, schema = EpiZooAnno, EpiZooAnnoConfig
        if not num_classes or options.setdefault('num_classes', num_classes) != num_classes:
            raise ValueError('Class vocabulary and checkpoint head dimensions differ')
    elif cancer:
        factory, schema = EpiZooCancer, EpiZooCancerConfig
        if from_backbone or num_cancer_types is not None:
            if not num_cancer_types or options.setdefault('num_cancer_types', num_cancer_types) != num_cancer_types:
                raise ValueError('Cancer labels differ from the embedding axis.')
    elif continuous or architecture in (None, 'EpiZoo'):
        factory, schema = EpiZooDI if continuous else EpiZoo, EpiZooConfig
    else:
        raise ValueError('Unsupported EpiZoo architecture')
    cfg = native_config(schema, options)
    with torch.device('meta'):
        model = factory(cfg)
        _apply_lora(model, state, lora)
    if annotation:
        declared = tuple((k, options[k]) for k in ('human_vocab_size', 'mouse_vocab_size') if k in options)
        model._agent_vocab_sizes = declared + sizes
    if annotation and from_backbone:
        model.classifier.to_empty(device='cpu')
        model.classifier.apply(lambda module: init_weights(module, cfg.init_range))
        state.update(('classifier.'+k, v) for k,v in model.classifier.state_dict().items())
    if cancer and from_backbone:
        if 'cancer_emb.weight' in state:
            raise ValueError('Select a backbone without an existing cancer embedding.')
        model.cancer_emb.to_empty(device='cpu')
        model.cancer_emb.reset_parameters()
        state['cancer_emb.weight'] = model.cancer_emb.weight.detach()
    synthesized = () if annotation else _add_fixed_loss_buffers(state, cfg, continuous=continuous)
    model.load_state_dict(state, assign=True)
    model._agent_synthesized_checkpoint_buffers = synthesized
    if not (from_backbone and (continuous or annotation)):
        model.eval()
    return model


def load_model(checkpoint_path=None, *, device='cpu', dtype=torch.float32, verified_sha256=None,
               architecture=None, config=None, lora=None, from_backbone=False,
               num_classes=None, num_cancer_types=None):
    """Strictly assign the selected EpiZoo destination, including any new task parameters."""
    from .weights import state_dict

    path = resolve_checkpoint_path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f'EpiZoo checkpoint not found: {path}')
    if dtype not in {None, torch.float16, torch.float32}:
        raise ValueError('Select torch.float16 or torch.float32 for EpiZoo conversion.')
    device = _resolve_device(device)
    if architecture == 'EpiZooCancer' and from_backbone:
        config = {'use_flash_attn': device.type == 'cuda', **(config or {})}
    before = _resource_file_snapshot(path)
    source = nullcontext((path, verified_sha256)) if verified_sha256 else _checkpoint_bytes_snapshot(path)
    with source as (file, pin):
        model = _restore_model(state_dict(file), architecture, config, lora, from_backbone,
                               num_classes, num_cancer_types)
        model.to(device=device, dtype=dtype)
        _check_resource_snapshot(path, before)
    model._agent_checkpoint_validated = True
    model._agent_checkpoint_path = str(path)
    model._agent_checkpoint_sha256 = pin
    model._agent_checkpoint_source_snapshot = before
    return model


def _validate_adata(adata: Any, species_cfg: _SpeciesConfig):
    if not isinstance(adata, ad.AnnData):
        raise TypeError("`adata` must be an anndata.AnnData object.")
    if adata.n_obs <= 0:
        raise ValueError("`adata` must contain at least one cell.")
    if not adata.obs_names.is_unique:
        raise ValueError("`adata.obs_names` must be unique to preserve cell identity.")
    if any(not str(name) for name in adata.obs_names):
        raise ValueError("`adata.obs_names` must not contain empty cell identifiers.")
    if getattr(adata, "isbacked", False):
        raise TypeError(
            "Backed AnnData matrices are not supported in v1; load a SciPy sparse "
            "matrix into memory without densifying it."
        )
    if adata.n_vars != species_cfg.raw_dimension:
        raise ValueError(
            f"{species_cfg.name} input must have {species_cfg.raw_dimension:,} raw "
            f"cCRE features; got {adata.n_vars:,}."
        )

    matrix = adata.X
    data = matrix.data if sp.issparse(matrix) else np.asarray(matrix)
    # Boolean storage represents the same 0/1 values as integer binary input;
    # native TF-IDF casts both to float32. This does not binarize count data.
    if np.issubdtype(data.dtype, np.complexfloating) or not (
        np.issubdtype(data.dtype, np.number)
        or np.issubdtype(data.dtype, np.bool_)
    ):
        raise TypeError("Sparse scATAC values must be real numeric counts.")
    if not np.all(np.isfinite(data)):
        raise ValueError("Sparse scATAC values must all be finite.")
    if np.any(data < 0):
        raise ValueError("Sparse scATAC values must be nonnegative.")
    return matrix


def _load_resources(
    species_cfg: _SpeciesConfig, resources_dir: str | Path | None
) -> _Resources:
    if isinstance(resources_dir, Mapping):
        frequency_path = Path(resources_dir['frequency']['path'])
        filter_path = Path(resources_dir['filter']['path'])
    else:
        resources_dir = resolve_resources_dir(resources_dir)
        frequency_path = resources_dir / species_cfg.frequency_filename
        filter_path = resources_dir / species_cfg.filter_filename
    for label, path in (("frequency", frequency_path), ("filter-index", filter_path)):
        if not path.is_file():
            raise FileNotFoundError(f"EpiZoo {label} resource not found: {path}")

    frequency_snapshot = _resource_file_snapshot(frequency_path)
    filter_snapshot = _resource_file_snapshot(filter_path)
    from agent.tools.data.authority_context import current
    authority = current()

    def source(path):
        if authority is not None:
            pin, = authority.files([path])
            return path, pin['sha256']
        payload = path.read_bytes()
        return BytesIO(payload), sha256(payload).hexdigest()

    frequency_source, frequency_sha256 = source(frequency_path)
    frequencies = np.load(frequency_source, allow_pickle=False)
    del frequency_source
    if frequencies.ndim != 1 or frequencies.shape[0] != species_cfg.raw_dimension:
        raise ValueError(
            f"{species_cfg.name} frequency resource must have shape "
            f"({species_cfg.raw_dimension},); got {frequencies.shape}."
        )
    if not np.all(np.isfinite(frequencies)) or np.any(frequencies < 0):
        raise ValueError("EpiZoo frequency resource must be finite and nonnegative.")

    filter_source, filter_sha256 = source(filter_path)
    frame = pd.read_csv(filter_source, index_col=0)
    del filter_source
    required_columns = {"cCRE", "idx"}
    if not required_columns.issubset(frame.columns):
        raise ValueError(
            f"EpiZoo filter resource must contain columns {sorted(required_columns)}."
        )
    if len(frame) != species_cfg.retained_ccres:
        raise ValueError(
            f"{species_cfg.name} filter resource must contain "
            f"{species_cfg.retained_ccres:,} rows; got {len(frame):,}."
        )
    if frame["idx"].isna().any() or not pd.api.types.is_integer_dtype(
        frame["idx"].dtype
    ):
        raise ValueError("EpiZoo filter `idx` values must be non-null integers.")

    filter_indices = frame["idx"].to_numpy(dtype=np.int64)
    if np.any(filter_indices[1:] <= filter_indices[:-1]):
        raise ValueError("EpiZoo filter indices must be unique and strictly increasing.")
    if filter_indices[0] < 0 or filter_indices[-1] >= species_cfg.raw_dimension:
        raise ValueError("EpiZoo filter indices are outside the raw feature dimension.")

    if frame["cCRE"].isna().any() or not frame["cCRE"].is_unique:
        raise ValueError("EpiZoo retained cCRE names must be non-null and unique.")
    retained_names = frame["cCRE"].astype(str).to_numpy()

    _check_resource_snapshot(frequency_path, frequency_snapshot)
    _check_resource_snapshot(filter_path, filter_snapshot)
    return _Resources(
        frequencies=np.asarray(frequencies),
        filter_indices=filter_indices,
        retained_names=retained_names,
        frequency_path=frequency_path,
        filter_path=filter_path,
        frequency_sha256=frequency_sha256,
        filter_sha256=filter_sha256,
    )


def _validate_retained_feature_order(
    adata: ad.AnnData, resources: _Resources
) -> None:
    actual = adata.var_names.take(resources.filter_indices).to_numpy()
    expected = resources.retained_names
    matches = actual == expected
    if not np.all(matches):
        first = int(np.flatnonzero(~matches)[0])
        raw_idx = int(resources.filter_indices[first])
        raise ValueError(
            "Input cCRE feature order does not match the EpiZoo reference at "
            f"raw position {raw_idx}: got {actual[first]!r}, expected {expected[first]!r}."
        )


@contextmanager
def _numpy_random_seed(seed: int) -> Iterator[None]:
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def _model_device(model: Any) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration as exc:
        raise ValueError("EpiZoo model has no parameters.") from exc


def _package_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def tfidf_matrix(matrix, frequencies, cell_number):
    from epizoo.data.processing import compute_idf, compute_tfidf_matrix

    if np.size(frequencies) != matrix.shape[1] or cell_number is None or cell_number <= 0:
        raise ValueError("TF-IDF requires one frequency per feature and a positive corpus size")
    idf = compute_idf(frequencies, cell_number)
    result = compute_tfidf_matrix(matrix, idf, scale_factor=10_000.0)
    return result.tocsr() if sp.issparse(result) else result


def prepare_tfidf(adata, species_cfg, resources_dir):
    matrix = _validate_adata(adata, species_cfg)
    resources = (resources_dir if isinstance(resources_dir, _Resources)
                 else _load_resources(species_cfg, resources_dir))
    _validate_retained_feature_order(adata, resources)
    matrix = sp.csr_matrix(matrix)
    # Sparse token ranking includes stored zeros. Keep the caller's storage intact.
    if not matrix.data.all():
        matrix = matrix.copy()
        matrix.eliminate_zeros()
    tfidf = tfidf_matrix(matrix, resources.frequencies, species_cfg.cell_number)
    return tfidf[:, resources.filter_indices], resources


def prepare_sentences(adata, species_cfg, resources_dir, *, continuous=False):
    from epizoo.data.processing import _build_cell_sentences

    matrix, resources = prepare_tfidf(adata, species_cfg, resources_dir)
    sentences = _build_cell_sentences(matrix, species_cfg.token_min)
    if continuous:
        return sentences, ad.AnnData(matrix, obs=adata.obs, var=adata.var.iloc[resources.filter_indices])
    return sentences, resources


def embed_cells(
    model: Any,
    adata: ad.AnnData,
    *,
    species: Literal["human", "mouse", 0, 1],
    resources_dir: str | Path | None = None,
    device: str | torch.device | None = None,
    batch_size: int = 4,
    max_length: int = 8192,
    random_sample: bool = True,
    random_seed: int = 0,
    use_amp: bool = True,
    num_workers: int = 0,
    show_progress: bool = True,
    cancer_type_ids=None,
) -> EpiZooEmbeddingResult:
    """Embed raw sparse scATAC cells with the validated EpiZoo pipeline."""
    from agent.tools.training_progress import observe_inference, phase

    species_cfg = _normalize_species(species)
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)):
        raise TypeError("`batch_size` must be an integer.")
    if int(batch_size) <= 0:
        raise ValueError("`batch_size` must be positive.")
    batch_size = int(batch_size)
    if isinstance(max_length, bool) or not isinstance(max_length, (int, np.integer)):
        raise TypeError("`max_length` must be an integer.")
    capacity = getattr(getattr(model, 'cfg', None), 'max_rank', MODEL_CONFIG['max_rank'])
    if not 2 <= int(max_length) <= capacity:
        raise ValueError(f"`max_length` must be between 2 and {capacity} inclusive.")
    max_length = int(max_length)
    if num_workers != 0:
        raise ValueError("EpiZoo wrapper v1 requires `num_workers=0`.")
    if isinstance(random_seed, bool) or not isinstance(random_seed, (int, np.integer)):
        raise TypeError("`random_seed` must be an integer.")
    random_seed = int(random_seed)
    if not 0 <= random_seed <= 2**32 - 1:
        raise ValueError("`random_seed` must be between 0 and 2**32 - 1.")
    if not isinstance(random_sample, (bool, np.bool_)):
        raise TypeError("`random_sample` must be a boolean.")
    if not isinstance(use_amp, (bool, np.bool_)):
        raise TypeError("`use_amp` must be a boolean.")
    if not isinstance(show_progress, (bool, np.bool_)):
        raise TypeError("`show_progress` must be a boolean.")

    _validate_loaded_model(model, species)
    input_obs_names = tuple(map(str, adata.obs_names))
    phase('preparing_data')
    cell_sentences, resources = prepare_sentences(adata, species_cfg, resources_dir)
    backend = _get_backend()
    dataset, collate = inference_dataset(cell_sentences, species_cfg, max_length,
                                         random_sample=random_sample, cancer_type_ids=cancer_type_ids)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )

    resolved_device = (
        _resolve_device(device) if device is not None else _model_device(model)
    )
    model.eval()
    with _numpy_random_seed(random_seed), torch.no_grad():
        embeddings = backend.extract_cell_embeddings(
            model,
            observe_inference(dataloader, cell_count=lambda batch: len(batch[0]), phase='embedding_inference'),
            device=str(resolved_device),
            use_amp=bool(use_amp),
            return_numpy=True,
            show_progress=bool(show_progress),
        )

    embeddings = np.ascontiguousarray(np.asarray(embeddings), dtype=np.float32)
    expected_shape = (len(input_obs_names), getattr(getattr(model, 'cfg', None), 'emb_dim', MODEL_CONFIG['emb_dim']))
    if embeddings.shape != expected_shape:
        raise RuntimeError(
            f"EpiZoo returned embeddings with shape {embeddings.shape}; "
            f"expected {expected_shape}."
        )
    if not np.all(np.isfinite(embeddings)):
        raise RuntimeError("EpiZoo returned nonfinite cell embeddings.")

    model_dtype = str(next(model.parameters()).dtype).removeprefix("torch.")
    metadata: dict[str, Any] = {
        "species": {"id": species_cfg.species_id, "name": species_cfg.name},
        "checkpoint": {
            "path": model._agent_checkpoint_path,
            "sha256": model._agent_checkpoint_sha256,
            "synthesized_fixed_buffers": list(
                model._agent_synthesized_checkpoint_buffers
            ),
        },
        "model_config": vars(model.cfg) if hasattr(model, "cfg") else dict(MODEL_CONFIG),
        "resources": {
            "frequencies": {
                "path": str(resources.frequency_path),
                "sha256": resources.frequency_sha256,
            },
            "filter_indices": {
                "path": str(resources.filter_path),
                "sha256": resources.filter_sha256,
            },
        },
        "preprocessing": {
            "raw_dimension": species_cfg.raw_dimension,
            "retained_ccres": species_cfg.retained_ccres,
            "cell_number": species_cfg.cell_number,
            "scale_factor": 10_000.0,
            "base_offset": 4,
            "species_offset": species_cfg.species_offset,
        },
        "batch_size": batch_size,
        "max_length": max_length,
        "random_sample": bool(random_sample),
        "random_seed": random_seed,
        "num_workers": 0,
        "device": str(resolved_device),
        "dtype": model_dtype,
        "amp": {
            "requested": bool(use_amp),
            "enabled": bool(use_amp and resolved_device.type == "cuda"),
        },
        "versions": {
            "torch": torch.__version__,
            "epizoo": _package_version("epizoo"),
            "numpy": np.__version__,
            "scipy": _package_version("scipy"),
            "anndata": _package_version("anndata"),
            "transformers": _package_version("transformers"),
            "flash_attn": _package_version("flash-attn"),
        },
    }
    return EpiZooEmbeddingResult(
        embeddings=embeddings,
        obs_names=input_obs_names,
        metadata=metadata,
    )


__all__ = ["EpiZooEmbeddingResult", "embed_cells", "load_model"]


def inference_dataset(sentences, species_cfg, max_length, *, random_sample=True, cancer_type_ids=None):
    from epizoo.data.datasets import (InferenceCellDatasetCancer, inference_collate_fn_cancer)

    backend = _get_backend()
    species = [species_cfg.species_id] * len(sentences)
    options = dict(max_length=max_length, random_sample=bool(random_sample))
    if cancer_type_ids is not None:
        return InferenceCellDatasetCancer(sentences, species, cancer_type_ids, **options), inference_collate_fn_cancer
    return backend.InferenceCellDataset(sentences, species, **options), backend.inference_collate_fn


def _expose_decoder_dimensions(model):
    from epizoo.models.lora import LoRALinear

    # Native compute_signal_loss reads this public Linear dimension after wrapping.
    for decoder in model.signal_decoder.decoders.values():
        if isinstance(decoder, LoRALinear):
            decoder.out_features = decoder.linear.out_features


def build_trainer(model, loader, config, lora):
    from epizoo.train.cancer import CancerTrainConfig, EpiZooCancerTrainer
    from epizoo.train.finetune import EpiZooFinetuneTrainer, LoRAConfig
    restored = getattr(model, '_agent_native_lora', {})
    if any(restored.get('use_'+group) for group in ('embedding','transformer','decoder')):
        if lora != LoRAConfig(**restored):
            raise ValueError('LoRA settings differ from the restored adapters.')
        # Native setup wraps the selected modules. Already restored adapters own
        # their parameters and frozen base layers before optimizer construction.
        lora = LoRAConfig()
    else:
        model._agent_native_lora = vars(lora)
    trainer_class = EpiZooCancerTrainer if isinstance(config, CancerTrainConfig) else EpiZooFinetuneTrainer
    trainer = trainer_class(model, loader, config, lora)
    _expose_decoder_dimensions(trainer.model)
    # Native GradScaler calls this non-AMP-aware optimizer only on finite updates.
    trainer.optimizer_updates = 0
    def observed_update(optimizer, args, kwargs):
        trainer.optimizer_updates += 1
    trainer.optimizer.register_step_post_hook(observed_update)
    return trainer


def save_final_weights(trainer):
    # The native periodic checkpoint already holds these exact weights on a save step.
    if trainer.global_step % trainer.cfg.save_steps == 0 and trainer.recent_ckpts:
        Path(trainer.recent_ckpts.pop()).replace(Path(trainer.cfg.output_dir) / 'model.pth')
    else:
        trainer.save_checkpoint('model.pth')


def fine_tune(model, data, species, resources_dir, output_dir, *, steps, device, batch_size,
              max_length, lora, continuous=False, cancer_type_ids=None, cca_alpha=1, **parameters):
    from epizoo.data.datasets import CellDataset, CellDatasetCancer, collate_fn, collate_fn_cancer
    from epizoo.train.cancer import CancerTrainConfig
    from epizoo.train.finetune import FineTuneConfig
    cfg = _normalize_species(species)
    sentences, prepared = prepare_sentences(data, cfg, resources_dir, continuous=continuous)
    dimensions = dict(human_num_ccres=model.cfg.human_vocab_size, mouse_num_ccres=model.cfg.mouse_vocab_size)
    config_type, collate = FineTuneConfig, collate_fn
    if continuous:
        from epizoo.data.datasets import CellDatasetDI
        dataset = CellDatasetDI(prepared, sentences, cfg.species_id, max_length=max_length,
                                cca_alpha=1, random_sample=True, **dimensions)
    elif cancer_type_ids is not None:
        config_type, collate = CancerTrainConfig, collate_fn_cancer
        dataset = CellDatasetCancer(sentences, [cfg.species_id] * len(sentences), cancer_type_ids,
                                    max_length=max_length, cca_alpha=cca_alpha, random_sample=True, **dimensions)
    else:
        dataset = CellDataset(sentences, [cfg.species_id] * len(sentences), max_length=max_length,
                              cca_alpha=1, random_sample=True, **dimensions)
    del prepared, sentences
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate)
    config = config_type(mode='sr_cca', max_steps=steps, output_dir=str(output_dir),
                            log_file=str(output_dir / 'training.csv'), device=device, **parameters)
    trainer = build_trainer(model, loader, config, lora)
    # Avoid a parameter-sized temporary tensor list in AdamW on single-GPU hosts.
    for group in trainer.optimizer.param_groups:
        group['foreach'] = False
        group['fused'] = trainer.device.type == 'cuda'
    from agent.tools.training_progress import observe_trainer, phase, trainer_observations
    observe_trainer(trainer, output_dir)
    trainer.train()
    phase('saving_checkpoint')
    trainer.model.training_observations = trainer_observations(trainer)
    save_final_weights(trainer)
    from dataclasses import asdict
    trainer.model._agent_training_config = dict(asdict(config), output_dir='.', log_file='training.csv',
        cca_alpha=cca_alpha, optimizer_fused=trainer.device.type == 'cuda')
    return trainer.model
