# Native Functions

Agent has two interaction modes. **AI Research** retains natural-language planning,
structured scientific clarifications, result continuation, result-scoped parameter
editing, grounded answers and existing scientific workflows. **Native Functions**
is a structured package/function runner. It never creates a conversation or calls
an Interpreter, LLM Planner, provider, model reviewer or language generator.

Choose **Native Functions**, then a package and an installed public function.
Search longer menus by name. Use **New workspace** in the toolbar to start
a separate workspace.
Provide the required inputs, enable only parameters you want to supply, and select
**Run**. Defaults shown in the form describe the installed implementation.
Unchecked arguments are omitted. Explicit null is different from omission. Native
errors are retained without substituting methods, changing parameters or retrying.

**Results** shows the active call and its cancellation control. Open **History**
to inspect a previous result while a call runs. Use **Downloads** for files and
**Call details** for identifiers and recorded arguments. For a later file
argument you can select a stored result file in this Session alongside
uploads. The file selector uses its result ID and artifact handle. A download
conversion has no independent stored file identity.

The Web operator configuration may omit `model_profiles` and `default_profile_id`.
Native execution then works without an OpenAI key or any other provider credential.
Existing scientific runtime/resource configuration and the
[native process boundary](native-execution.md) still apply.

Use **MEME Suite** for direct XSTREME, SEA and Tomtom calls with managed FASTA
and MEME motif files. The [motif enrichment guide](motif-enrichment.md) describes
the native operands, qualified runtime and downloadable reports.

## EpiAgent and EpiZoo objects

For a configuration parameter such as `cfg`, select the named configuration
and supply JSON options. The native constructor supplies defaults. Leave an
optional parameter unchecked to omit it.

Choose an installed model or select **Model · .pth + JSON** and upload weights.
Uploaded weights restore the named architecture by default. Put native settings
or the exported model descriptor in `config`. An exported descriptor supplies
the architecture, so you can omit it from the outer options. When supplying
native settings, include values that tensor shapes cannot identify, such as a
nondefault attention head count or LoRA scale.
For a supported transfer, name the destination and set `from_backbone` to
`true` in the model options. For example, to initialize an annotation head on
an EpiZoo backbone with two attention heads, use

```json
{"architecture":"EpiZooAnno","from_backbone":true,"classes":["B","A"],"config":{"num_heads":2}}
```

For an existing classifier, preserve its exact class order. For a DataLoader,
select a tokenized H5AD and supply the dataset class, observation columns,
batch size and dataset options. The
constructor pairs the dataset with its native collator. In a trainer, choose
the model source and training inputs separately. Use the JSON fields for
model, loader and training options. Annotation training also offers a
validation file.

EpiZooSeq stores fixed group embeddings separately from its weights. For a
full checkpoint, set `architecture` to `EpiZooSeq`, provide `config` and select
the ordered NPY matrix or supply `group_embeddings` inline. The exported NPY
contains these rows. Initializing from installed SEAM also needs the embeddings.
An installed EpiZooSeq bundle includes them.

EpiAgent checkpoint continuation uses the explicit parent in this Session.
Exact resume compares input content and construction choices. An identical
upload under a new name is acceptable. The trainer checks its actual settings
and batch stream. Warm starts keep the ordered label checks.

## Installed API metadata

AI Research and Native Functions share the installed signatures for overlapping
functions. The service reads a package once per runtime path and process. Restart
the service after replacing a runtime in place. Configure the operator resource
library or the applicable runtime override. Without a runtime, AI Research marks
signature information as unavailable. A configured worker failure is reported.
Required values, omitted arguments, explicit nulls and native expression defaults
are distinct. Type and editor hints describe inputs without validating the science.

Python discovery reads public functions in the configured package's root, `pp`,
`tl`, `pl`, `metrics`, `get`, `utils` and `logging` namespaces. Signatures, defaults
and reliable native choices come from installed Python implementations. Imported
EpiScanpy aliases to Scanpy retain their actual implementation. This is broader
than the former hand-maintained matrix function map; it is not a claim that every
function's required objects or return values have adapters.

R discovery reads installed documentation, namespace exports and formals,
including applicable S3 default and S4 method formals. Calls use native dispatch.
The editor shows expression defaults as text and leaves evaluation to R.
R S4-specific objects are not interchangeable with matrices or data frames.
MACS3 discovery reads its installed argparse definitions and invokes the selected
subcommand as argv, without a shell. A CLI option without a null representation
cannot accept explicit null. No user-provided Python/R source, expressions,
executable path or imported module is accepted.

The general Python, R and CLI workers require Linux Bubblewrap with user
namespaces. They run offline in the supervised process with a private
working directory and read-only runtime and selected source mounts.
MEME Suite and licensed MSBio retain their specialized launchers.
Runtime locations are operator-owned. Python matrix runtimes retain MatrixPackage
configuration; shared R/CLI locations use `native_runtimes.py`. A discoverable API
can still require an unavailable object adapter or return an unsupported type.
Those are representation limitations, not scientific judgments about the data.

## Inputs and output preservation

The input menu lets you override suggested types with **Text**, **JSON**,
explicit null, or language-specific representations. Python accepts a tuple
from an array and a dictionary from ordered key/value pairs. Use an array for
positional extras and an object for keyword extras. Supply all preceding
positional arguments when adding positional extras. For R, choose a list to
preserve nested members and NULLs, or a vector to request native coercion.

Use **Ordered files** to append uploads and move members up or remove them.
Each operand keeps its own filename in a separate directory. **Directory**
uses the browser folder picker and retains relative paths. For example,
choose the 10x folder for Scanpy `read_10x_mtx` and set `gex_only` if needed.
Empty member files are represented explicitly. Browser folder selection
cannot convey empty subdirectories. Archives are ordinary files.

Select a managed output filename or **Output directory** for destination
arguments. Paths are relative to private scratch space. A directory selection
creates the directory before the call. To let a tool create a new directory
itself, supply a managed filename for its path. Generated files retain their
relative layout inside the complete ZIP under `files/work/`. Individual
downloads use distinct internal names.

Supported Python construction includes H5AD → AnnData, explicit CSV/TSV → pandas
DataFrame, a selected table column → list, inline JSON/list/array, NumPy NPY,
SciPy NPZ or Matrix Market sparse data, and managed native file copies. Parsing and
orientation choices are structural declarations; Agent infers no organism, assay,
genome, normalization or coordinate system. Original files remain unchanged.

R accepts dense arrays and sparse matrices (including explicitly oriented H5AD matrices), native
CSV/TSV data frames, vectors and lists. Native R returns
use RDS for atomic, tabular, sparse, nested and suitable S3/S4 objects, retaining
their classes, dimensions and bounded structural metadata. Objects with
live resources (including external pointers, connections, environments or
functions) get a type summary and an export diagnostic, including resources
nested in slots or attributes. An RDS download can depend on the installed
packages and external files. Arbitrary uploaded RDS/Pickle objects remain
unsupported.

Python direct returns preserve scalar values, strings, booleans, null, ordered
lists/tuples, dictionary keys/order, NumPy arrays/scalars, sparse matrices, pandas
tables, Polars tables and AnnData. Typed files and `result.json` retain full values;
browser previews are bounded separately. Objects without a portable export
get a type summary. A failed optional export leaves the native call status
and other outputs intact. The result shows export diagnostics separately.

Check **Save after execution** on an argument to retain its final value,
including an in-place change. For file inputs this saves the private copy.
For trainers it saves the model. Runtime helpers such as DataLoaders and
tokenizers have no save control. R saves the supplied object, so a local
copy created inside an R function must be returned to be visible. A saved
input does not imply a change. A null return without files is a valid result.

Matplotlib Figures and Axes, including members of ordinary lists, tuples and
dictionaries, retain their actual native types and export their actual parent
Figure as PNG and SVG. References to the same Figure share one export. These
are **visual representations** of the native plot.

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

Calls are independent. Use History to inspect or download earlier results.
Supply fresh arguments for each call. There is no previous-result picker
or general object restoration.

## Shared owners and retained research adapters

The structured boundary binds one existing AgentPlan directly to AgentRuntime's
prepared execution entry. PlanExecutor, RunStore, process isolation, cancellation,
NativePublication, verification authority, SessionTurn and scientific
download preparation are shared with AI Research. There is no second scheduler,
result database or scientific authority. A Session in this interface stores calls
and their verified products without conversational Interactions or model profiles.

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

### EpiAgent OSP objects

Select `epiagent` in Native Functions. `utils.generate_adata_for_OSP` takes a
tokenized reference AnnData with original pretrained embeddings in the selected
obsm slot. Its return carries source sentences, matched target sentences, target
TF-IDF rows, condition labels and OT lineage. For global matching, supply
explicit null for `cell_type_label`.

For `train.fine_tune_epiagent_for_OSP`, construct the model from the installed
original human checkpoint with architecture `EpiAgent_OSP`. For `classifier_model`, use
**classifier · JSON** with the embedding dimension and class count. Construct the training DataLoader from
the matched AnnData with Dataset `CellDatasetForOSP`, the condition column, and
the same two `perturbation_labels` in resting/stimulated order. The native
trainer saves model, classifier and loss history. CUDA users can select fused
AdamW. Its optimizer moments stay on the training device across iterations.

For `inference.infer_reconstructed_signals`, load the matching trained weights.
Construct the DataLoader with `TestCellDatasetForOSP` and **resting Query cells**
using the local resting label, `shuffle=false` and `dataset_kwargs.is_random=false`.
Use `condition_column=null` for an explicitly resting-only DataLoader without
condition metadata. The OSP test collator enables PER. A plain CellDataset and
`infer_cell_embeddings` extract observed CLS states from the same checkpoint.
Reconstruction can also return the conditioned CLS embedding. Global native OT
accepts `cell_type_label=null`.
Set `need_cell_embeddings=false` for just the continuous decoder output.
Direct EpiAgent and EpiZoo training calls show observed phases, elapsed time and
completed iterations while running. When native optimizer counters are available,
the step also shows successful and skipped updates. Verification and publication
determine the final call status after the iteration budget has been reached.

EpiZoo joint modeling exposes the native `build_ccre_map`, `build_joint_ccre_maps`, `get_joint_ccre_count`, `transfer_epizoox_joint_state_dict`, `CellDatasetJoint` and `InferenceCellDatasetJoint` interfaces. The EpiZooX trainer and cell-embedding function share their existing callable identities. The cross-species Harmony comparison and neighbor-vote transfer are composed AI Research operations. See the [EpiZooX lifecycle guide](epizoo-model-lifecycle.md).

### EpiZooCancer objects

Select `epizoo` and `train.EpiZooCancerTrainer.train`. Construct an
`EpiZooCancer` from the official human resource with the exact training labels,
or supply matching trained weights and the ordered cancer labels. Use a tokenized input with
`CellDatasetCancer` and its native collator. Bind an observed cancer column
with its saved label mapping, or pass explicit native embedding indices.
The trainer accepts the native training mode, sequence-embedding freeze
setting and LoRA configuration. Saved models and datasets retain their
label mappings when supplied. Saved datasets also retain their integer indices.

Supply the matching model for `inference.embeddings.extract_cell_embeddings`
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
