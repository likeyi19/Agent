# Native Functions

Agent has two interaction modes. **AI Research** retains natural-language planning,
structured scientific clarifications, result continuation, result-scoped parameter
editing, grounded answers and existing scientific workflows. **Native Functions**
is a structured package/function runner. It never creates a conversation or calls
an Interpreter, LLM Planner, provider, model reviewer or language generator.

Choose **Native Functions**, then a package and an installed public function.
Provide the required inputs, enable only parameters you want to supply, and select
**Run**. Defaults shown in the form describe the installed implementation.
Unchecked arguments are omitted. Explicit null is different from omission. Native
errors are retained without substituting methods, changing parameters or retrying.

**Results** shows the active call and its cancellation control. Open **History**
to inspect a previous result while a call runs. Use **Downloads** for files and
**Call details** for identifiers and recorded arguments.

The Web operator configuration may omit `model_profiles` and `default_profile_id`.
Native execution then works without an OpenAI key or any other provider credential.
Existing scientific runtime/resource configuration and the
[native process boundary](native-execution.md) still apply.

Use **MEME Suite** for direct XSTREME, SEA and Tomtom calls with managed FASTA
and MEME motif files. The [motif enrichment guide](motif-enrichment.md) describes
the native operands, qualified runtime and downloadable reports.

## EpiAgent and EpiZoo objects

Select a preprocessing function to operate on an uploaded matrix or an accepted
AnnData result. For inference, choose a library checkpoint for the model input
and construct a native DataLoader using a tokenized H5AD or a previous tokenization
result. Specify the dataset class, observation column, batch size and native
dataset options. The function runs against those supplied objects. An EpiZoo
trainer additionally takes its native training and LoRA configurations. Each
module's native LoRA flag defaults to false. Model outputs store state dictionaries
and the architecture and adapter settings needed to restore them.

## Installed API metadata

Python discovery reads public functions in the configured package's root, `pp`,
`tl`, `pl`, `metrics`, `get`, `utils` and `logging` namespaces. Signatures, defaults
and reliable native choices come from installed Python implementations. Imported
EpiScanpy aliases to Scanpy retain their actual implementation. This is broader
than the former hand-maintained matrix function map; it is not a claim that every
function's required objects or return values have adapters.

R discovery reads installed namespace exports, formals and available S3 default
method formals, plus reliably inspectable S4 Matrix method formals. Calls use the exported function with native dispatch; R defaults
that are expressions remain **Native default** and are never evaluated by the UI.
R S4-specific objects are not interchangeable with matrices or data frames.
MACS3 discovery reads its installed argparse definitions and invokes the selected
subcommand as argv, without a shell. A CLI option without a null representation
cannot accept explicit null. No user-provided Python/R source, expressions,
executable path or imported module is accepted.

Runtime locations are operator-owned. Python matrix runtimes retain MatrixPackage
configuration; shared R/CLI locations use `native_runtimes.py`. A discoverable API
can still require an unavailable object adapter or return an unsupported type.
Those are representation limitations, not scientific judgments about the data.

## Inputs and output preservation

Supported Python construction includes H5AD → AnnData, explicit CSV/TSV → pandas
DataFrame, a selected table column → list, inline JSON/list/array, NumPy NPY,
SciPy NPZ or Matrix Market sparse data, and managed native file copies. Parsing and
orientation choices are structural declarations; Agent infers no organism, assay,
genome, normalization or coordinate system. Original files remain unchanged.

R accepts sparse matrices (including explicitly oriented H5AD matrices), native
CSV/TSV data frames, vectors and supported accepted R objects. Native R returns
use RDS for atomic, tabular, sparse, nested and suitable S3/S4 objects, retaining
their classes, dimensions and bounded structural metadata. Preservation checks
`saveRDS()` / `readRDS()` equality in the selected installed runtime. Objects with
live resources (including external pointers, connections, environments or
functions) are refused explicitly, including resources nested in slots or
attributes. A checked round trip does not establish cross-system portability or
independence from external files. Arbitrary uploaded RDS/Pickle objects remain
unsupported. Representation failures retain the successful native completion.

Python direct returns preserve scalar values, strings, booleans, null, ordered
lists/tuples, dictionary keys/order, NumPy arrays/scalars, sparse matrices, pandas
tables, Polars tables and AnnData. Typed files and `result.json` retain full values;
browser previews are bounded separately. Unsupported object arrays and specialized
objects fail representation honestly. In-place changes are detected from actual
object state and saved separately from returns. Native filtering may change axes.
A successful null return with no mutation or file output is a valid no-data result.

Matplotlib Figures and Axes, including members of ordinary lists, tuples and
dictionaries, retain their actual native types and export their actual parent
Figure as PNG and SVG. References to the same Figure share one export. These
are **visual representations**, not restorable Python Figure/Axes objects; neither
they nor enclosing collections containing them are offered as native object
inputs. Independently restorable collection members remain selectable.

New pyplot-managed figures still open after a native call are also captured,
including calls returning `None`. Those visual artifacts appear under produced
files while the actual return remains `None`. Agent never re-plots data or changes
native `show`, `save`, `copy` or `inplace` arguments. A figure closed by the native
function without returning it or saving a file cannot be recovered. R graphics
devices opened by the call are closed after native completion to finish their
actual files (for example, the runtime's default `Rplots.pdf`); no new plot or
display device is introduced.

Actual generated files are preserved in the managed invocation context. Downloads
include individual native data files and a complete output archive. Existing
accepted-file identities and transfer budgets apply. Saved scientific output is
not truncated to fit a browser table, and no scientific result is manufactured
for presentation. Image previews use actual generated image files.
Returned figure previews appear with their typed values; produced files have a
single download listing, and other serialized data and the complete ZIP appear
under Downloads. PNG/JPEG/WebP previews use the same verified artifact endpoint.
SVG and PDF remain downloadable files.

Choose **Accepted result** on a later input to reuse an exact earlier output.
The server resolves Session/Revision/step authority and pinned files, never a
filename or browser cache. Calls remain independent and explicit. Compatible
AnnData outputs can cross Python packages; supported R outputs can cross R
packages. An unavailable cross-language object representation is reported rather
than silently converted. No workflow or extra preprocessing is inferred.

## Shared owners and retained research adapters

The structured boundary binds one existing AgentPlan directly to AgentRuntime's
prepared execution entry. PlanExecutor, RunStore, process isolation, cancellation,
NativePublication, verification authority, SessionTurn, Revision and scientific
download preparation are shared with AI Research. There is no second scheduler,
result database or scientific authority. A Session in this interface stores calls
and accepted Revisions without conversational Interactions or model profiles.

`run_scanpy`, `run_snapatac2`, `run_episcanpy`, `run_signac` and the existing R/CLI
research ToolSpecs remain AI-facing scientific adapters: their workflow ports,
raw/reference construction and specialized accepted scientific contracts are still
required. They are not user-facing function choices in Native Functions. The
repeated Python callable map is removed; both routes use installed callable
resolution. Signature/default introspection is shared. Historical publication
profiles remain readable with their exact meanings.

Research method constraints and Stage 2 result-scoped typed parameter bindings
remain in their existing owners. Direct-call-specific conversational examples and
prompt directions are retired. AI Research does not depend on native form state,
and the form does not pass through research interpretation or planning.

The implementation and bounded verification record is the
[dual-mode report](../../../agent-data/acceptance/dual-mode-2026-11-10/REPORT.md).
The focused [output-completion report](../../../agent-data/acceptance/native-functions-output-2026-11-11/REPORT.md)
records genuine native examples, object restoration, delivery checks and limits.
Scientific methods and earlier conditional acceptance conclusions are unchanged.

### AnnData dataset operations

Choose **Agent** for `split_cells` and `summarize_cell_observations`. These
structured calls use the shared AnnData, sklearn and pandas scientific owners
with the existing accepted result and download paths. A partition subset can
be selected as the input of a subsequent dataset operation in the same Native
Functions Session. See the [dataset guide](dataset-exploration-and-partitioning.md)
for inputs, subset size semantics and output files.

### EpiAgent OSP objects

Select `epiagent` in Native Functions. `utils.generate_adata_for_OSP` takes a
tokenized reference AnnData with original pretrained embeddings in the selected
obsm slot. Its return carries source sentences, matched target sentences, target
TF-IDF rows, condition labels and OT lineage. For global matching, supply
explicit null for `cell_type_label`.

For `train.fine_tune_epiagent_for_OSP`, construct the model from the installed
original human checkpoint with architecture `EpiAgent_OSP`. Construct
`model.classifier` with embedding dimension 512 and two classes, then bind its
accepted return as `classifier_model`. Construct the training DataLoader from
the matched AnnData with Dataset `CellDatasetForOSP`, the condition column, and
the same two `perturbation_labels` in resting/stimulated order. The native
trainer saves model, classifier and loss history. CUDA users can select fused
AdamW. Its optimizer moments stay on the training device across iterations.

For `inference.infer_reconstructed_signals`, select the accepted trained model.
Construct the DataLoader with `TestCellDatasetForOSP` and **resting Query cells**
using the local resting label, `shuffle=false` and `dataset_kwargs.is_random=false`.
Use `condition_column=null` for an explicitly resting-only DataLoader without
condition metadata. The OSP test collator enables PER. A plain CellDataset and
`infer_cell_embeddings` extract observed CLS states from the same checkpoint.
Reconstruction can also return the conditioned CLS embedding. Global native OT
accepts `cell_type_label=null`.
Set `need_cell_embeddings=false` for just the continuous decoder output.
An accepted OSP Dataset can also supply a DataLoader directly using the
`cell_loader` object's accepted `source` and options such as `batch_size`.
Direct calls execute the selected native function with the explicit objects.

Direct EpiAgent and EpiZoo training calls show observed phases, elapsed time and
completed iterations while running. When native optimizer counters are available,
the step also shows successful and skipped updates. Verification and publication
determine the final call status after the iteration budget has been reached.

EpiZoo joint modeling exposes the native `build_ccre_map`, `build_joint_ccre_maps`, `get_joint_ccre_count`, `transfer_epizoox_joint_state_dict`, `CellDatasetJoint` and `InferenceCellDatasetJoint` interfaces. Use the returned maps and datasets when constructing the native post-training or inference objects. The EpiZooX trainer and cell-embedding function share their existing callable identities. The cross-species Harmony comparison and neighbor-vote transfer are composed AI Research operations. See the [EpiZooX lifecycle guide](epizoo-model-lifecycle.md).

### EpiZooCancer objects

Select `epizoo` and `train.EpiZooCancerTrainer.train`. Construct an
`EpiZooCancer` from the official human resource with the exact training labels,
or select an accepted Native Functions model. Use a tokenized input with
`CellDatasetCancer` and its native collator. Bind an observed cancer column
with its saved label mapping, or pass explicit native embedding indices.
The trainer accepts the native training mode, sequence-embedding freeze
setting and LoRA configuration. Saved models and datasets retain their
label mappings when supplied. Saved datasets also retain their integer indices.

Select the accepted model for `inference.embeddings.extract_cell_embeddings`
or `inference.mutations.score_mutations_loa`. Construct a DataLoader with
`InferenceCellDatasetCancer` and the same mapping. This uses the cancer-aware
native forward and the existing SEAM and decoder interfaces.

[Native GOATOOLS](gene-ontology-enrichment.md#native-functions) provides
`GOEnrichmentStudyNS.run_study` over an explicit native population, study IDs,
and installed ontology and annotation references.

For downstream EpiZoo mutation analysis, Native Functions exposes
`epizoo.inference.variant_prioritization.select_high_impact`,
`nearest_genes`, `read_cgc_tier1`, `driver_gene_enrichment`,
`compare_candidate_hits`, and `aggregate_driver_hit_loa`, as well as
`scipy.stats.fisher_exact`. These functions take structured values or explicit
managed files. `epizoo.data.variants.read_variants` also accepts MAF, with an
optional file-level cancer label. `prepare_variants` offers the recovered
noncoding MAF deduplication as an explicit parameter. The PyRanges gene
association requires the EpiZoo `variant-prioritization` optional dependency.
