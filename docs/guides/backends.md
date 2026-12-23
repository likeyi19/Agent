# Scientific backend installation

Agent manages code-only snapshots of both scientific backends under
[`third_party/epizoo/`](../../third_party/epizoo/) and
[`third_party/epiagent/`](../../third_party/epiagent/). Agent scientific owners call
these packages for representation learning, supervised classification and continuous accessibility imputation. For representation learning AI Research offers
`extract_cell_embeddings` and `fine_tune_foundation_model` for human EpiAgent
(hg38) and human or mouse EpiZoo (hg38 or mm10). Supply an explicit step budget
in loop iterations for training. The publication records executed iterations,
successful optimizer updates and AMP-skipped updates separately. Reports describe a
checkpoint as fine-tuned when training recorded at least one successful optimizer
update. A zero-update checkpoint remains available for inference. Its report shows
that training completed with zero updates. Older records can have an unrecorded
update count. Embedding reports use the selected checkpoint's training history.

Agent's EpiAgent embedding extraction uses batch size 64 and a single-process
DataLoader (`num_workers=0`) by default. An explicit batch size takes precedence.
The Buenrostro2018 long-sequence RTX 4090 benchmark measured 3.31 cells/s and
18.02 GiB peak reserved VRAM at batch 64, compared with 3.39 cells/s and 6.44 GiB
at batch 4. EpiZoo embedding extraction defaults to batch 4. Training uses its
own operation defaults. AI Research displays completed inference cells and elapsed
time while the model runs, followed by result saving and publication checks.

Preparation binds the installed resource ID and asks for a choice if multiple versions fit. An unlabeled matrix with finite nonnegative integer-valued accessibility can enter count-based preprocessing with its measurement left unspecified. Fractional values without a measurement may require clarification. Use already normalized native TF-IDF only with operations that explicitly support it. Select the saved model to embed another compatible dataset. The
compact H5AD preserves observation order and exposes `X_epiagent` or `X_epizoo`
to compatible native analysis functions. EpiZoo UFE training defaults to FFT/LoRA/LoRA
in embedding, transformer and decoder order. All eight strategies are available
in the result parameter editor. Direct native calls use upstream defaults.
The EpiZoo native Trainer form exposes editable retained cCRE dimensions in the
Dataset configuration (700,460 human and 814,020 mouse for the pretrained model).
Download model.pth and training.json from the accepted result. To reuse weights
outside Agent, supply the recorded architecture and the matching ordered BED,
frequency array and EpiZoo filter where applicable. The training JSON records
resource identities and hashes. Set AGENT_DELIVERY_CHECKPOINT_BYTES and
AGENT_DELIVERY_TEMPORARY_BYTES to accommodate the full checkpoint snapshot.


Each snapshot's `SOURCE.json` records its upstream revision, original and included
file hashes, exclusions and packaging/test amendments. EpiZoo is pinned to
`252d6847470146ad3c586f4dfa9faa2c680f0321`; EpiAgent is pinned to
`9c4b7902537b14871bdb13d2fad43bff9974310a`. SWC-3 adds an optional observation
callback to native EpiZoo `build_ccre_map()` before temporary mapping files are
removed; its algorithm and numerical defaults remain unchanged. `SOURCE.json`
records this exact amendment and preserves original upstream hashes.
The EpiZoo revision includes the Figure 6e–f genomic-track implementation and
Figure 6g–h sequence attribution, candidate extraction and attribution logos.
It also includes cancer-conditioned training and inference, MAF parsing, and
native variant prioritization. `SOURCE.json` records the original research
notebooks, synchronized file identities and the Agent training progress observer.
EpiZoo declares `pyBigWig` in its `sequence` and `full` extras, and PyRanges
`0.1.4` in `variant-prioritization` and `full`. Managed EpiAgent UFE, SCA, RDI,
OSP and PT use fused AdamW on CUDA. AdamW's moment tensors stay on the training
device across iterations. For FP32 parameters, the two moments occupy about
8 bytes per trainable parameter alongside weights, gradients and activations.
Full-parameter runs may therefore need more GPU memory. Existing accepted model
checkpoints contain model weights and remain usable.
Original MIT licenses and attribution remain; EpiZoo's SEAM configuration also
retains its Apache-2.0 notice and DNABERT-2/MosaicBERT attribution. See
[EpiZoo NOTICE](../../third_party/epizoo/NOTICE) and
[EpiAgent provenance](../../third_party/epiagent/UPSTREAM.md).

For managed cell model execution, use `cpu` or `cuda` and specify a device
index when needed, such as `cuda:1`. The worker uses native PyTorch spelling
for these values and retains the original request in its provenance.

## Training history

AI Research and Native Functions deliver `training_history.tsv`, a loss plot
(`training.png`) and `training_summary.json` alongside the native outputs.
The summary gives the last measurement per split and available update counts.
Explicitly disabling native EpiAgent logging leaves the table empty and omits
the plot. The native OSP per-iteration report remains available.

Each row identifies the completed step and one-based epoch. `split` separates
validation from training. `window_steps` gives the actual number of training
steps averaged, including a final short window. EpiZooSeq reports epoch-to-date
means and identifies the training phase. Specialization restarts the step count.
EpiAgent records the rate set for that iteration. EpiZoo records the rate
after scheduling. A completed step can include an AMP-skipped optimizer update.
Blank metric fields indicate unavailable observations. Annotation's
`best_val_loss` is blank until the first validation and includes the current
result on validation rows.

Expand **Training curve** to inspect the run from the first reading through
the latest. Long curves retain up to 120 original points per split, doubling
the sampling interval as needed. Switch metrics in the header or hover over
a reading for its timing.
Hover or use the arrow keys on the graph to inspect unsmoothed values.
The download includes the full history. Interrupted attempts retain their
written rows in the run workspace. Exact checkpoint continuation carries
forward the saved prefix and unfinished logging window when available.
Older checkpoints without those records begin reporting at the next observation.

EpiAgent loads warm-start weights into the native model and starts a new
optimizer and history. Ordered labels and decoder features must still correspond
when recorded. Continuation also restores optimizer, scheduler, scaler, random
states, counters and batch position for the same scientific inputs and training
configuration. Native code hashes, versions and device details describe the
producing environment. They can differ across compatible runs. Numerical
reproducibility across hardware or software versions is not guaranteed.

## Install in the qualified environment

Use the existing Linux x86_64 / Python 3.11 numerical and CUDA environment. The
[constraints](../../requirements/backend-constraints.txt) record the tested stack,
including PyTorch 2.7.1+cu128 and FlashAttention 2.8.3. They constrain installation;
they do not provision CUDA, drivers, R or unrelated scientific tools. Provision
those dependencies explicitly before installing the model backends on a new host.

From the Agent repository root:

```bash
conda activate agent
python -m pip install -c requirements/backend-constraints.txt \
  -r requirements/backend-runtime.txt
python -m pip install --no-deps --no-build-isolation -r requirements/backends.txt
python -m pip check
python -I -B -c 'import epizoo, epiagent; print(epizoo.__file__); print(epiagent.__file__)'
```

Both origins must be inside this repository's `third_party/` tree. Editable
installation is deliberate: changing the repository location requires reinstalling
these two packages. The original independent research checkouts are unnecessary
for Agent deployment and must not be added to `PYTHONPATH`. `PYTHONPATH=src`
continues to expose Agent itself for its existing module entry points.

The optional [backend runtime group](../../requirements/backend-runtime.txt) pins
PyTorch Geometric, CPU Faiss, POT and their previously missing HTTP dependencies.
It is not a prerequisite for unrelated H5AD/Web/PCA use. EpiAgent's package metadata
now declares its existing graph import and the installable `faiss-cpu` distribution.
EpiZoo's NumPy/AnnData declarations match the already qualified 2.4.6/0.12.19
environment; its upstream 2.1.2/0.12.10 declarations remain recorded in the source
manifest. FS-3C changed no previously installed dependency version to resolve this
metadata mismatch. Future numerical-stack changes require appropriate qualification.

## Scientific resources and explicit use

Weights, references and datasets remain outside Git under the configured
`agent-data/` layout. The [scientific storage guide](scientific-storage.md) owns
current deployment paths and existing configuration. EpiZoo consumes the exact
configured checkpoint and species vocabulary/frequency files; SEAM's code and
tokenizer configuration are in `third_party/epizoo/config/SEAM_config/`, while its
checkpoint is in `resources/models/seam/pretrained/`.

For representation learning, install a `representation_model` entry through
`ScientificResourceLibrary.install` for each model and feature space. Its resource
contains `method`, `species`, `assembly` and a `files` mapping with exact path,
SHA-256 and size for each file. Both model families require `checkpoint`,
`vocabulary` (ordered cCRE BED), and `frequency`. EpiZoo additionally requires
its species-specific `filter` index. Human EpiAgent uses the base pretrained
checkpoint and the corrected EpiAgent document frequencies. When the library
holds several versions, `model_resource_id` selects the intended entry. Reusing
a trained model on its training species binds the exact entry from its manifest.
Select the model once. Cross-species EpiZoo embedding uses the target species'
preprocessing entry and verifies that its base checkpoint matches the trained model.

Target-species initialization, post-training and inference use the shared representation worker. See the [EpiZooX workflow](epizoo-model-lifecycle.md) for resource selection and model reuse.

The UFE representation model uses the EpiAgent base checkpoint, its document-frequency
array and the ordered human cCRE BED. EpiZoo uses separate frequency and filter files.
The two human models share the BED by byte identity. Native Functions exposes these
model families and their installed public calls through the same managed runtime.
For supervised annotation, train a classifier on a selected observation column or
an explicitly associated cell-label table, then predict on a separately bound query.
The trained model publication pairs its checkpoint with the ordered class vocabulary
and preprocessing identity. An external classifier uses a `representation_model`
entry with `task=cell_type_classification`, a `classes` file and, for EpiZoo,
its annotation architecture. Official human EpiAgent-B (brain) and EpiAgent-NT
(other tissues) entries carry their official name and tissue scope. Official prediction
keeps the original class indices, names and probabilities alongside the native rare-class
filtered labels (default threshold 0.005).
The filtering threshold must be finite and between 0 and 1 inclusive. If the
threshold exceeds the frequency of the most common predicted category, lower
the threshold to that frequency or disable filtering.

Agent-managed cell sentence preparation, training, inference and downstream
embedding extraction default to native random sampling in rank order
(`is_random=True` in EpiAgent and `random_sample=True` in
EpiZoo). Sampling applies only to token sequences longer than `max_length - 2`,
leaving room for both special tokens. The run seed controls sampling. The full
observed TF-IDF reconstruction target and supported cCRE feature space remain
intact. Direct Native Functions calls use the native constructor defaults and
honor explicitly supplied sampling arguments.

EpiZoo imputation defaults to FFT/FFT/FFT in embedding, transformer and decoder order. The eight module strategies also apply to imputation. Supervised annotation uses the native annotation trainer.

Continuous imputation training uses the observed native TF-IDF as the reconstruction
target. EpiAgent uses the MSE signal head and EpiZoo uses EpiZooDI. Restore the accepted
imputation model to reconstruct all supported features, an ordered explicit selection,
or the top features by summed input TF-IDF (default 50,000). The resulting H5AD stores
continuous decoder outputs in X and identifies them as `imputed_tfidf`. For evaluation,
supply reference native TF-IDF with the corresponding preprocessing resource identity
and `matrix_semantics=native_tfidf`. Constant profiles have undefined Pearson correlation.


## Updating the snapshots

Update intentionally from an identified upstream source, retain licenses, compare
all scientific module/configuration bytes, and record any packaging amendments.
Run affected scientific/owner tests and native compatibility checks with explicit
resources. Keep generated build metadata, caches, wheels and test output out of
the source snapshot. Use the existing disposable-output conventions in the
[development guide](operating-and-development.md).

## EpiAgent reference data integration

In AI Research, select one merged human hg38 H5AD and request
`integrate_reference_data`. Identify the observation column for the reference
batches (default `dataset`). Each of at least two observed batches needs two
or more cells. A cell type column is optional and defaults to `cell_type` when
present. QDM can use it for later label transfer. For measured accessibility, the shared
model input preparation aligns cCREs or projects peaks, or obtains native region
counts from accepted fragment ancestry. For an already transformed reference,
declare `native_tfidf` and supply the exact ordered human cCRE axis. Supplied
sentences must match the accessible cCREs and their TF-IDF ordering.
The resource list pins the selected checkpoint, vocabulary and frequency file.
For measured counts, Agent applies the managed frequency during global TF-IDF.
For precomputed input, Agent checks the ordered vocabulary and retains the
supplied TF-IDF values. The original frequency file used to produce those
values is unverified. RDI records this distinction in `tfidf_frequency_usage`
in the training manifest and the integrated reference.

The notebook budget is 200,000 alternating iterations with model and classifier
AdamW learning rates 0.0005 and 0.00001, batch size 5, 30,000 Noam warmup
steps, checkpoint interval 50,000 and logging interval 1,000. Use `steps` to
request a bounded run. The default inference batch size is 8 and seed is 0.
The integrated reference retains the selected source matrix, observations and
both `X_epiagent_zero_shot` and `X_epiagent_rdi`. Its provenance identifies the exact model weights and
canonical UTF-8 training JSON (sorted keys, compact separators). Batch IDs for
reference inference are indices into the ordered `batches` list. Matching
lineage uses the same batch indices for each OT pair. Lineage and classifier weights accompany the model for training audit.

Integration publishes training history, optimizer diagnostics and matching lineage
without a benchmark. For a measured input, the reference also retains sparse
canonical TF-IDF in `obsm['X_epiagent_rdi_tfidf']`. For precomputed input,
`X` already holds that matrix. This lets a later PCA comparison use the original
transformation even if the researcher supplied peaks on a different feature axis.

Request [integration evaluation](scientific-results-and-evaluation.md#reference-integration-and-query-mapping)
separately or as a downstream step. Only batch scores use scIB. For scIB 1.1.7
the iLISI executable must run on the host. To build it locally follow the README
in `scib/knn_graph`. kBET requires R with kBET, rpy2 and anndata2ri.

In Native Functions select an individual EpiAgent module callable. For a
pretrained `EpiAgent_BC`, choose the backbone resource and supply the batch
count. The classifier constructor takes `embedding_dim` and `num_classes`.
Select its accepted return for the trainer's `classifier_model`. DataLoader
construction accepts `CellDatasetForRDI` or `TestCellDatasetForRDI`, a sentence
column and a batch-ID column containing encoded integers. Standalone Dataset
returns can also supply the native collators.

### EpiAgent query data mapping

In AI Research, attach a human hg38 query H5AD and select the accepted RDI
model and integrated reference under **Configured resources**. The same-plan
model port also accepts the manifest produced by `integrate_reference_data`.
`map_query_data` restores the trained BC checkpoint and inherits its inference
batch size, sequence length, token sampling setting and seed. Query inference
omits batch IDs. Measured counts use the pinned preprocessing resources.
Precomputed TF-IDF retains its values and valid sentence ordering, with the
original frequency identity recorded as unverified.

The default `k=20` must fit the reference population. Each query has K neighbors
by squared Euclidean distance and K by cosine similarity in the 512-dimensional
embedding space. The two predictions use independent pandas mode votes. The
recorded reference label column supplies both votes when complete. Missing or
incomplete reference labels retain all reference cells for mapping. The
original query annotations stay in the mapped H5AD. The mapping summary reports
prediction counts and the fraction of identical L2 and cosine votes. Accuracy
requires an independent `evaluate_cell_predictions` classification step for
each requested method against the selected query labels.

For a read-only follow-up, AI Research offers the unique result of the active
scientific Revision, including after conversational turns. An explicit result
selection takes precedence. Choose the intended result when several independent
results could answer the question. New scientific requests use normal input
preparation.

One publication contains `query.h5ad`, `neighbors.tsv.gz` and `metrics.json`.
Request joint analysis for a combined embedding. Compare transferred labels
with independent query annotations using classification evaluation. The compressed table preserves
reference cell IDs, ranks and native scores for both searches, including when
the reference has no usable labels.

In Native Functions, select **epiagent → utils.label_transfer_for_QDM** and
bind a combined AnnData. Set `return_neighbor_details=True` to retain the
ordered reference IDs, optional labels, indices and scores in
`uns['epiagent_qdm_neighbors']`. Set `cell_type_key` to explicit null for
mapping only. The return value is the query AnnData.

## Exact optimal transport in EpiAgent

Set the optional positive integer `ot_max_iterations` to change POT's
`numItermax` per solve. The default is 2,000,000. A request such as
`steps=100, ot_max_iterations=10000000` sets two independent limits.
Increasing the solver budget does not guarantee convergence.

The parameter applies to OSP and PT training, RDI integration, cell-state
reference construction and Wasserstein distance in OSP response evaluation
and experimental cCRE knockout evaluation. The native OSP and RDI AnnData
functions expose the same option. PT prediction evaluation does not use OT.
Step details show the effective budget and available stage status. Progress
counts completed groups when a total is known. Run diagnostics retain the
population sizes, solver times, status codes and warnings.

Within one AI Research Session, a new OSP or PT training request can use
verified work from an earlier attempt, including one that failed downstream.
Preparation retains ordered unconditioned CLS vectors, ranked cell sentences
and sparse TF-IDF. For supplied native TF-IDF the original matrix remains the
source. Each request checks the input and model resources and prepares the
measured feature axis again. Training and embedding extraction currently
share `batch_size`, so changing it requires new extraction. A changed OT
budget requires new matching. The matching table is reusable only after
all groups succeed. Changes to training steps, learning rate or warmup can
reuse both stages. Each new training starts from the original backbone.

These stage files belong to their producing Run. They do not create a
trained model or a selectable Revision. Keep that Run and its files
available for reuse. Ordinary accepted result selection is unchanged.

## EpiAgent stimulation response

Use `train_osp_model` with the installed original human hg38 EpiAgent backbone,
one reference condition column and the exact resting and stimulated labels.
Default OT matches each resting cell within its annotated type to a stimulated
target. Additional stimulated cells remain reconstruction samples. Explicit
`matching_mode=global` uses all stimulated targets and allows an unannotated
reference. The OT table preserves input and target identities.

Select the accepted OSP checkpoint for `predict_osp_response`. A Query can
contain any mixture of cell types. Supply `query_population=resting_only` for
a file identified as entirely resting. Mixed inputs use the selected or
inherited condition column. Use `query_resting_label` and
`query_stimulated_label` to identify local values with the **same trained
experimental contrast**. Optional annotation describes known overlap with
Reference. Missing annotations leave generalization unverified. Sequence length
defaults to the training value and can be changed within the rank capacity
(2–8192, including CLS and SEP).

The primary H5AD stores continuous decoder outputs in X, including negative
values, and trained-encoder CLS representations in `obsm/X_epiagent_osp`
(with PER) and `obsm/X_epiagent_resting` (without PER). Prediction uses only resting
cells. Use the independent response summary for signal and change distributions.
Historical predictions can also contain
coordinates in `uns/osp_state_projection`.
`uns/osp_prediction` identifies the model, source, measured input, feature
resources and contrast. An entirely resting Query is sufficient.

Use `evaluate_cell_predictions` with `evaluation=perturbation_response` and the
fixed prediction as `input_path`. The OSP measurement and provenance distinguish
it from PT. Use the original mixed Query or explicitly select another compatible
`reference_path`. Specify `reference_label` for the condition column,
`control_label` for resting cells and `stimulated_label` for stimulated cells.
Preparation reuses the original contrast only on the matching source and field.
The measured populations need no pairing with one another. Original resting
IDs must match the prediction. External measured data use the same preprocessing
resources and cCRE identities. Native TF-IDF must be finite and nonnegative.
Missing external frequency declarations remain unverified.

The independent evaluation fits observed on predicted population means with
an intercept. It repeats this fit after subtracting the same measured resting
mean on both sides. Each R² covers all cCREs or the 1,000 highest-ranked measured
DA cCREs. The latter space also defines the Euclidean Wasserstein distance.
`ot_max_iterations` defaults independently to 2,000,000. Fewer than 1,000 DA
features leave those top-set metrics unavailable. At each requested N, direction
accuracy reports available upward and downward counts and their pooled fraction
correct. A missing direction has no score and partial sets are marked incomplete.

Request `project_response_umap` with a measured reference for a joint UMAP of all three states. This reuses
both prediction embeddings and compatible observed stimulated embeddings in
historical predictions. Otherwise only observed stimulated cells are encoded
with the original trained encoder. With a separate reference, the plot shows
the original Query resting and predicted states alongside measured stimulated
reference cells. The measured resting reference supplies the common numerical
baseline for changes. Population sizes may differ. Signal evaluation does not
load weights.
An evaluation can follow prediction in the same plan or use an existing result.
If evaluation fails, the verified prediction can supply a subsequent evaluation.

Check `training.json` for optimizer updates and skipped AMP iterations, and
`training_metrics.json` for per-iteration losses. A short budget can end before
the first update. Model transfer, preprocessing, architecture and contrast are
recorded in the training publication. Retain the manifest and its checksum for
exact reuse. The native method and benchmark are described in the
[EpiAgent paper](https://doi.org/10.1038/s41592-025-02822-z).

### Evaluation figures and numerical results

Evaluation draws applicable figures by default. Set `plot=false` to keep
metrics and tables alone. For clustering, reference integration, classification
and PT or OSP evaluation, `plot_umap=false` keeps the other figures and
skips layout work. These options belong to the evaluation. Sequence prediction
uses `plot=true` only when a score heatmap or track is requested.

Fixed clustering reports show metric bars. RDI compares the selected scores
and uses independent representation layouts for batch and annotation views.
Classification shows counts and normalized confusion, per-class metrics,
composition and Sankey flows. It compares both labelings on shared coordinates.
Use `coordinates_path` or `umap_slot` to select a layout, or identify a
Scanpy graph with `neighbors_key` or an embedding with `use_rep`. The
`label_correspondence` analysis accepts ordered `label_stages` without
requiring a reference truth assignment. The numerical flows remain available
when rendering is disabled.

Once an evaluation is accepted, select that result in AI Research and ask
for a view. For example, ask “Draw the confusion matrix and per-class scores
from this evaluation” or “Plot the saved per-cell Pearson distribution.”
These requests work after numerical-only evaluation. You can also supply
a compatible table with the same columns. For confusion counts, label the
first column `reference` or `reference \ prediction` and put predicted classes
across the columns. Agent can normalize these counts by reference class.
Fractions alone cannot recover cell totals. If the matrix contains only zeros
and ones with at most one 1 per row, a counts plot needs confirmation that
the input contains counts. Both interpretations give the same normalized plot.
For Pearson distributions, keep
`pearson_r` and its `cell_id` or `ccre_id` axis. Keep `reference_cell_type`
when the correlations use cell-type means.

To recolor a saved UMAP, choose the layout and observation field. A layout
can use its own labels or a field such as batch on the verified source.
Agent aligns that field to the evaluation layout by cell ID, including when
the source has extra cells or a different row order. For RDI, specify the
representation when several layouts are available. Display requires no new fit.

### Foundation model result figures

Prediction publishes the fixed H5AD. A figure or evaluation can use that file
again, including after a failed downstream step. Select the result explicitly.

* For SCA label counts and proportions, use `summarize_cell_observations` on
  the desired predicted or rare-filtered fields. Color an existing layout with
  the selected field. For a maximum class probability histogram, request
  `evaluate_cell_predictions` with `evaluation=class_probability`. Select
  `probability_slot` if several probability matrices are present. Classification
  metrics and confusion plots use `evaluation=classification`.
* For DI, `evaluation=imputation_distribution` compares delivered cell and cCRE
  values with the corresponding measured values on the same native TF-IDF
  scale, including implicit zeros. `evaluation=imputation` computes Pearson
  correlations by cell, feature and, when applicable, measured cell type.
  Both take a measured `reference_path`. Prepared matrices can identify their
  shared vocabulary, frequency and applicable EpiZoo filter directly by digest.
* For PT and OSP, `evaluation=response_summary` plots distributions of predicted
  mean signal. Supply the corresponding measured controls in `reference_path`
  for changes by cCRE, summaries and the largest positive and negative changes.
  The original input can identify the selected controls. For a separate file
  specify `reference_label` and `control_label`. Cell identities, context,
  cCREs and TF-IDF preprocessing must correspond. Performance evaluation uses
  `evaluation=perturbation_response` with measured outcomes.

UFE publishes embeddings. The independent integration evaluation can show
requested representations by batch and by an optional annotation.

### Choosing and reusing UMAP coordinates

For one dataset, select a compatible representation and native `tl.umap`.
Scanpy and epiScanpy use their respective neighborhood graphs. SnapATAC2
uses the selected representation directly. The same choices apply to
compatible zero-shot and fine-tuned cell embeddings. To change colors on
an existing projection, select the saved coordinates and the desired fields.

Use `project_response_umap` for a joint view of an OSP or PT prediction
and its input cells. The projection uses the paired encoder representations
saved with the prediction. A supplied H5AD needs the PT or OSP measurement,
paired embeddings and corresponding cell and condition identities. The projection
seed defaults to zero. Changing it leaves the prediction seed used for
measured-cell token sampling unchanged. Evaluation uses `umap_seed` and
can reuse a selected `states.h5ad` via `coordinates_path`. Without that
selection, a response comparison uses available input and predicted vectors.
It never loads the model for a default figure.
The projection stores the joint vectors in `obsm/X_epiagent`. A PT control appears once even when several
targets were predicted for it. Each cell and target pair retains its own
prediction. No performance evaluation is required.

Set `include_measured=true` to request measured outcomes from the linked
source or select a compatible measured reference. The additional cells
require a linked prediction with the trained encoder and compatible preprocessing.
Explicit `false` excludes measured outcomes. When the setting is omitted,
a supplied reference includes them. A conflicting setting and reference
are rejected. Adding a population requires a new joint fit. Both state
and condition plots use the same `obsm/X_umap` in `states.h5ad`. Recolor
that result to keep the coordinates fixed.

### Train and reuse a human PT model

`train_pt_model` takes a human hg38 Reference, a perturbation column, a control label and an iteration budget. Select the supervised genes and optionally a matching context column and experimental modality. The model vocabulary contains the resolved genes with measured perturbation cells in the Reference. Unchecked genes stay in the graph. Their cells are excluded from zero-shot matching, continuous decoder feature selection and gradient fitting.

In AI Research, specify `training_genes` to name the supervised set or
`held_out_genes` to name its complement. Preparation resolves both against
the measured non-control panel using HGNC identities. If both are given, they
must partition the panel exactly. Explicit `supervision=all` selects every
measured perturbation. Otherwise the checklist lets you select the training
set. New selections reach the worker as a single positive list. Resuming an
older checkpoint preserves its signed list or its implicit all-gene default.
The worker verifies the prepared panel against the reference before fitting.
Physical row filtering changes which
perturbations can enter the graph. If asked to distinguish the two operations,
choose removal only when those cells should leave the reference entirely.
Independent population filters apply to either choice. To change an accepted
split, edit the supervised genes or use a guided request to name holdouts.
Changing the graph or split requires a new training run.

Training uses the managed original EpiAgent checkpoint and its canonical vocabulary and frequency files. The GO mapping is the pinned GEARS Dataverse 6153417 conversion in `resources/references/ontologies/go/gears-dataverse-6153417/gene-to-go.json.gz`, with approved human names resolved using the managed HGNC reference. Training publishes a checkpoint, ordered decoder axis, per-gene OT matches and configuration. The default decoder covers the 50,000 highest summed training TF-IDF features. `feature_mode` also accepts `all` and `explicit`. Use `top_n` with `top` for a different training-ranked width.

When provisioning PT, include the original gzipped mapping alongside the HGNC
release in the deployment payload. Verify SHA-256
`372438e6b892fb6b4e26f04596a333eb8cc643ff17232beff2fe1f1c1b3bac73`
before installation and at the destination. The destination is relative to
the parent of the configured library directory. The EpiAgent model registration
covers the checkpoint, BED and corrected document frequencies. The GEARS file is
a separate training dependency. GO enrichment annotations have a different
format and role. Preparation checks both annotation resources before panel
selection and execution verifies the exact files again. Existing PT models
carry their trained graph. Prediction and evaluation require no fresh GO graph.
Independent PT evaluation uses Scanpy in the Agent environment.

`predict_pt_response` restores that model for one or several panel genes. Declare `query_population=control_only` or identify the controls in a mixed Query with `by_condition`. The output has one row per selected gene and query cell, continuous decoder values, both cell embeddings and an ordered feature axis. The change table uses the measured Query controls as its baseline. Experiments from a previously unseen cell line can supply Query cells. Cross-context prediction accuracy requires independent measurements.

PT, gene-based knockout and perturbation evaluation share the approved HGNC
component. A managed unified marker reference already supplies it. A deployment
without markers can register the approved HGNC complete-set TSV independently
using the same operator library and verified release metadata.

```python
library.install("approved_hgnc", {"approved_hgnc": {"path": str(source), "sha256": verified_sha256}},
                version=release, label=label, provenance=provenance, usage=usage, own_files=True)
```

The operator supplies a canonical absolute source path and a verified SHA-256.
Registration validates the HGNC fields and approved records. Matching copies
share a content identity. For new training, expose one distinct HGNC release
in the deployment catalog. Prediction and evaluation use the recorded digest
when present. The HGNC component alone cannot supply marker annotation.

AI Research provides training, accepted model selection, prediction and independent evaluation through the Registry. Its gene checklists display approved symbols and HGNC IDs. Training counts pool original experimental labels that resolve to the same gene. Native Functions exposes installed package interfaces, including the EpiAgent metric function.

A selected context column defines the populations for matching or summarization. Omitting it pools cells, including when a cell line column exists. Each predicted change subtracts the mean of the corresponding measured Query controls. Modality annotations describe the experimental panel. Mixed annotations do not produce separate modality-specific estimates.

### Evaluate a fixed PT response

Use `evaluate_cell_predictions` with `evaluation=perturbation_response` to compare a
saved prediction H5AD with an independently selected measured H5AD. The prediction
contains continuous values in X, declares `uns.matrix_semantics=pt_predicted_tfidf`,
and identifies the target gene on each row (default `obs.target_gene`). The reference
can contain raw measured accessibility or prepared `native_tfidf`. Raw data are aligned to the full hg38 cCRE vocabulary and transformed with the matching EpiAgent global TF-IDF before decoder selection. A measured peak set may coincide with the decoder. Its measured counts follow the same canonical alignment and normalization. If the source is known to omit counts, those original cell totals cannot be reconstructed. Prepared signals carry the same
`frequency_sha256` and `vocabulary_sha256`. Reference columns may have a different
order or include additional cCREs. The evaluator aligns them to the decoder by ID.

Select `reference_label` and `control_label` for the measured comparison. Supply
`context_column` to compare each target within matching contexts in both files.
Omitting the context pools both populations. Measured perturbation labels resolve through the same managed HGNC vocabulary. Unmatched reference labels appear in the metrics. Prediction and measured
cell IDs can differ. An optional prediction `obs.training_role` identifies the
target's relationship to training.

Following the [official PT notebook](https://github.com/xy-chen16/EpiAgent/blob/main/demo/Fine-tuning%20EpiAgent%20for%20perturbation%20prediction.ipynb),
Scanpy Wilcoxon compares measured perturbed cells with measured controls on the
aligned decoder axis. Features are ranked by ascending adjusted p-value, both
overall and separately for positive and negative log fold changes.
Metrics include population-mean Pearson correlation
over all decoder features and the top 1,000 measured DA features, alongside the
measured control baseline. For fewer than 1,000 DA features, the available-feature
PCC is recorded separately. Direction accuracy uses the actual number of available
features per direction at each requested N. Zero predicted change counts as incorrect
for a measured directional change. The combined fraction pools correct calls across
directions. The metrics file records missing populations, denominators and undefined
correlations. Figures and a cCRE-level change table accompany informative DA results.

### EpiAgent in-silico cCRE knockout

AI Research supports four independent operations for measured human hg38 accessibility. Each uses the shared EpiAgent resource, native inference, publication, and result download paths. Select the official pretrained checkpoint or an accepted UFE training result. Selecting the trained model also selects its preprocessing resources. Use the existing UFE operation when training is part of the research question.

| Operation | Scientific inputs | Principal outputs |
| --- | --- | --- |
| `simulate_ccre_knockout` | A measured Query, or a selected reference and synthetic Query. Select target cCREs and scenarios. | Original and edited CLS embeddings and their difference, target coverage, deleted token IDs, paired effects, optional matched random controls |
| `build_cell_state_reference` | A state column and two values, or two measured population files. Optional synthetic reference size and seed. | Reusable reference embeddings, requested and realized proportions, matched source population, pair indices, transport costs and masses |
| `analyze_knockout_state_shift` | An accepted knockout and reference, optional neighbor count | Before and after scores, paired changes, exact reference neighbors and squared Euclidean distances |
| `evaluate_ccre_knockout` | An accepted knockout, measured perturbation cells, an observed label column and scenario-to-label mapping, optional shared context column | Before and after exact Wasserstein distances, signed differences, matched population counts and observed embeddings |

For direct selection, enter canonical coordinates as a list or comma-separated text. To select from overlapping regions, supply zero-based half-open intervals. For gene-based selection, supply gene symbols or aliases and select from the returned canonical cCREs. The default window spans the strand-aware 5,000 bases upstream of each hg38 transcript TSS and includes the TSS base. The candidate list shows proximity and available measured accessibility. Each selected gene relationship is retained in the targets table. Proximity alone does not establish regulation. Scenario modes are `independent`, `joint`, `both` and `custom`. Custom combinations are a JSON object mapping scenario names to selected targets. A random repeat deletes as many effective tokens from each cell as the target scenario actually removed.

Local TF-IDF uses canonical column totals fitted on the unmodified Query or the two original reference states. Zero denominators receive a floor of one. Global mode uses the model resource's frequencies. Both rank measured values divided by fixed frequency, breaking equal ranks in canonical feature order. EpiAgent samples overlength sentences without replacement in rank order, reserving two positions for CLS and SEP. Deletions preserve order without refilling. An accessible target can fall outside the sample. A target absent from all effective sentences yields zero deletions and zero displacement. Euclidean and defined cosine effects describe the original CLS space. The population H5AD retains the unmodified measured or synthetic Query separately from model embeddings.

The continuous reference matches each State B cell to the State A cell with greatest mass in uniform cosine-cost optimal transport. Synthetic cells sample shared and exclusive accessible cCREs from each matched pair and preserve their measured values. Reference labels use requested, uniformly sampled State B fractions. Synthetic Query cells have a separate random stream and default fraction 0.5. State scoring uses the mean requested fraction of the exact Euclidean nearest neighbors, with default `k=20` capped at reference size. A positive paired change points toward State B on this reference. Evaluation uses uniform empirical populations and Euclidean ground cost in full CLS space. A negative distance change means greater similarity to the selected observed population under that metric.

Accepted references supply the model, settings and fitted weights to later comparisons. A separately prepared knockout can be compared by preparing new paired embeddings in the reference context while preserving both original publications. UFE reuse checks the measured population and preparation, original tokenizer resources, checkpoint, ordered cell identities and effective tokens. For reference cells the population H5AD records a per-cell effective token digest. A missing or different digest leads to ordinary baseline inference. A Query may select its inference device and batch size independently. The reference saves its PCA mean and components alongside the coordinates. Before/after Query positions use these same axes. For dense displays the displacement panel shows mean paired vectors by spatial bin. Scoring continues to use individual cells and full CLS vectors. The signed score panel uses the selected State A and State B identities.

When a new reference requires paired inference, the state result publishes `comparison.h5ad` and the corresponding `comparison-coverage.tsv.gz`, `comparison-cells.tsv.gz` and `comparison-scenarios.tsv.gz`. These carry the exact scenario order and count-matched controls used for scoring. When the accepted knockout is compatible, its manifest identifies the existing evidence. Grouped experimental evaluation records the union of Query and observed contexts for each scenario. Rows with both populations have distances; unavailable rows record the counts and missing side. If no context is comparable the evaluation table and status explain the outcome and the operation publishes zero distance figures.

The reference PCA is a display projection. All quantitative comparisons use full-dimensional embeddings. Exact transport requires dense pairwise work space, so a researcher can explicitly select representative populations. Computational effects and synthetic coordinates require independent biological validation.

The production method follows the paper's population matching, synthetic mixtures and continuous scoring. It fixes study-level frequency weights, edits the effective paired input directly and retains missing targets as no-ops. The paper's forced promoter insertion and cohort-specific selection belong to its experiment. [EpiAgent paper and Figure 5](https://doi.org/10.1038/s41592-025-02822-z) · [Upstream knockout notebook](https://github.com/xy-chen16/EpiAgent/blob/9c4b7902537b14871bdb13d2fad43bff9974310a/demo/In-silico%20cCRE%20KO.ipynb)
