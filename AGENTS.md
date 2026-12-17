# Production filesystem

The manual service uses `agent-data/config/operator-manual.json`, the sole
`resources/library`, the `researcher-manual` ManagedWorkspace and the private
top-level `tmp/`. Use the [manual service guide](docs/guides/manual-web-testing.md)
for startup and shutdown. The [storage guide](docs/guides/scientific-storage.md)
identifies the curated datasets, resource owners and retained acceptance records.
ScientificResourceLibrary keeps its index under `resources/library/`. Managed
payloads live in the scientific category directories beside it. Each curated
dataset lives directly under its project or model family in `datasets/`.
Current annotation uses SnapATAC2 Gene Activity, gene annotation and the managed
unified Marker reference. Historical MAESTRO milestone records describe the
retired integration.

# General dataset exploration and partitioning (DE-1 + DS-2)

The Lab implementation extends `inspect_scATAC` and
`summarize_cell_observations` with stored AnnData metadata, descriptive
statistics, categorical evidence and optional figures. `split_cells` uses
native sklearn allocation and the shared AnnData row-slicing owner. Each
published subset has an exact, independently selectable dataset identity in
Scientific Inventory and Current Focus. AI Research owns these dataset
workflows. Native Functions retains historical dataset previews and downloads.

The researcher accepted DE-1 and DS-2 in Lab Web, including shared multilingual
parameter grounding and JSON declaration member patterns. The
[dataset guide](docs/guides/dataset-exploration-and-partitioning.md) describes
the contracts. The [Lab engineering report](../agent-data/acceptance/data-subsetting/de-1-ds-2/REPORT.md)
and [manual grounding report](../agent-data/acceptance/data-subsetting/de-1-ds-2/manual-grounding-correction/REPORT.md)
record the verification. The researcher approved publication and source-only A100
synchronization using its existing environment and scientific resources.

# Structured names and scientific continuation (DS-2A + SCA-1)

The researcher accepted structured partition names and classifier prediction
through clarification with exact model and query identities. Direct lineage
uses the consumed collection member while the partition retains its complete
operation history. Managed cell models use native PyTorch device spelling with
explicit indices preserved. The [Lab acceptance report](../agent-data/acceptance/data-subsetting/ds-2a-sca-1/REPORT.md)
and [release record](../agent-data/acceptance/data-subsetting/ds-2a-sca-1/final-release/REPORT.md)
record verification and the researcher-operated source-only A100 update.

# General-purpose GWAS enrichment (FMI-4B2-B3)

The researcher independently accepted FMI-4B2-B3, including the R2 Catalog
simplification and the final species-agnostic resource binding correction.
`analyze_gwas_enrichment` uses original genomic intervals from standalone
inputs or accepted original and refined cCRE landscapes. Canonical Preparation
matches declared species and assemblies to compatible installed association
resources or researcher-supplied loci. The selected resources determine which
shared-population projections are analyzed. The complete NHGRI-EBI Catalog
index uses the official curated association placements and fixed EFO hierarchy.
Native bedtools and NumPy own overlap and random-count sampling. Figure-only
edits reuse accepted statistics. Native Functions exposes direct package calls
with zero Provider calls.

The [GWAS enrichment guide](docs/guides/gwas-enrichment.md) describes the inputs,
statistics and delivery. The
[final acceptance report](../agent-data/acceptance/foundation-model-integration/fmi-4b2-b3/r2/REPORT.md)
records the full-resource verification, Firefox delivery, focused scope check
and inherited regression limits.

# General-purpose DNA motif enrichment (FMI-4B2-B2)

The researcher independently accepted B2, R1 and R2.
`analyze_motif_enrichment` uses native MEME Suite 5.5.9 XSTREME, SEA and Tomtom
with the existing JASPAR 2026 CORE resource.
Canonical Preparation binds exact DNA or complete reference intervals,
stable populations, explicit control correspondence and accepted original or
refined cCRE members. Native Functions exposes direct zero-Provider calls.
See the [motif enrichment guide](docs/guides/motif-enrichment.md) for the
scientific inputs, runtime and delivery. The
[final acceptance report](../agent-data/acceptance/foundation-model-integration/fmi-4b2-b2/REPORT.md)
records the Firefox figure and download verification, regression results and
scientific limits.

# General-purpose Gene Ontology enrichment (FMI-4B2-B1)

The researcher independently accepted B1 and R1, including the
direction-aware human–mouse heatmap rendered from the accepted statistics.
AI Research supports standalone gene sets and exact macro-cCRE composition
through Canonical Preparation. GOATOOLS 1.6.9 owns the enrichment statistics.
Study and custom background identifiers bind to their respective resources,
and figure-only edits reuse the accepted statistics. Native Functions retains
its direct GOATOOLS route with zero Provider calls.

The [GO enrichment guide](docs/guides/gene-ontology-enrichment.md) describes the
inputs, method and delivery. The
[final acceptance report](../agent-data/acceptance/foundation-model-integration/fmi-4b2-b1/REPORT.md)
records the focused regression results, inherited failures and visual review.

# FMI-3A2 scientific answers and Guidance

Scientific Dialogue and Guidance each generate the response once. The application
validates schema, accepted citations, comparison operands and freshness. Guidance
also binds Registry capabilities and application-owned readiness. Earlier accounts
of paragraph review describe historical acceptance. See the
[scientific results guide](docs/guides/scientific-results-and-evaluation.md).

# Foundation model integration (FMI-1R)

AI Research uses `extract_cell_embeddings` and `fine_tune_foundation_model` for
human EpiAgent and human or mouse EpiZoo. Canonical Preparation binds the library
resource and input measurement. Native Functions constructs explicitly selected native
objects and uses shared execution and publication. FMI-4A uses the same representation execution and publication owners for target-species initialization, post-training and unified embedding extraction. See the [target-species guide](docs/guides/epizoo-model-lifecycle.md).
See the [backend guide](docs/guides/backends.md) and [FMI-1R review](../agent-data/acceptance/foundation-model-integration/fmi-1/closeout/REPORT.md).
Earlier milestone descriptions below record their respective acceptance scopes.

# Iterative cell-type annotation final closeout (2026-11-26)

The registered annotation operation uses the managed phase6b-v2 database,
SnapATAC2 Gene Activity, S0-M4, D3 Top-5/5%, and B-Q3-70 sibling support. The
annotation coordinator uses the shared native matrix worker for parent-local
refinement. Depth defaults to three levels. Standalone differential peaks and
Scanpy grouping projection retain their native owners. Earlier annotation
methods are available through accepted historical records.

The researcher accepted Phase 8C-R3 and authorized this cumulative source review,
scoped cleanup, one reviewed commit, and a normal push to `origin/main`. The
[annotation guide](docs/guides/cell-type-annotation.md) describes current
resource, execution and delivery behavior. The
[closeout report](../agent-data/acceptance/iterative-cell-type-annotation/final-closeout/REPORT.md)
records regression boundaries, scientific limitations and Git verification.

# ICTA-S2-D-4 cell identity replacement (2026-11-22)

The historical D-4 acceptance used frozen D-3B-3 V2 for initial and retained
child identities and native SnapATAC2 differential peak evidence for child
retention. The
[D-4 acceptance report](../agent-data/acceptance/iterative-cell-type-annotation/icta-s2d4-v2-integration-2026-11-22/REPORT.md)
records verification, scope and the replacement recommendation.

# Native parameter and scientific I/O contract consolidation (2026-11-18)

Selected SnapATAC2 BAM extraction prepares one effective barcode tag or regex
through the existing Candidate/Requirement/Answer owners. The raw owner shares
its condition with Registry native metadata and the member editor. Registry
semantic ports and selected native owners expose storage/matrix guarantees;
Compiler and canonical Preparation reject known incompatible contents before
execution. Fragment H5ADs do not imply X, and compact representations and selected
layers retain their actual native consumers. No workflow recipe is imposed.
The [engineering report](../agent-data/acceptance/iterative-cell-type-annotation/icta-fresh-e2e-2026-11-18/contract-remediation/REPORT.md)
owns bounded verification and independent review. Prior failed G1 evidence remains
exact.

# Raw inspection retirement and specialized declaration contract cleanup (2026-11-18)

The standalone `inspect_raw_scATAC` capability, dedicated Raw Intake Manifest,
BAM/FASTQ inspection implementations, verification and publication/report routes
are retired. Native SnapATAC2/Chromap workflows and processed-H5AD inspection retain
their existing owners. Shared FASTQ member checks and historical accepted-fragment
library-context integrity remain. Specialized Interpreter Schema and Parser targets
share `raw_handoff.target()`, including operation-dependent EpiZoo relationships;
entry targets never prescribe a complete scientific workflow. The engineering
[report](../agent-data/acceptance/iterative-cell-type-annotation/icta-post-spp-2026-11-18/contract-cleanup/REPORT.md)
owns offline verification and independent review. Original acceptance evidence stays
exact. Older raw inspection descriptions below record historical behavior and do
not restore the deleted capability.

# ICTA-4B production annotation integration (2026-11-12)

The current request replaces the sole `annotate_scATAC_cell_types` operation with
ICTA-4A deterministic coordination and hierarchical publication. Approved native
science and thresholds remain unchanged. Retire the executable MAESTRO route,
reuse existing planning, source binding, Runtime/RunStore, scientific delivery,
Web and result-scoped parameter owners. Native Functions remains direct and
zero-provider. Preserve original data/resources and historical acceptance evidence.
The [annotation guide](docs/guides/cell-type-annotation.md) describes current behavior;
the [report](../agent-data/acceptance/iterative-cell-type-annotation/icta-4b/REPORT.md)
owns verification and incomplete boundaries. This request supersedes older
no-iteration wording only for ICTA-4B. No ICTA-4C, paid/browser or large PBMC/GLUE
campaign, staging, commit or push is authorized.

# ASW Scientific Clustering Parameter Selection (2026-11-11)

The current request authorizes one bounded shared ASW scan for native SnapATAC2,
Scanpy and epiScanpy Leiden resolution, epiScanpy Louvain resolution, and epiScanpy
K-means/hierarchical num_clusters. This supersedes the earlier no-optimizer scope
only for these six adaptations. Explicit researcher values, result edits and native
default requests prevail; Native Functions remains zero-provider and unoptimized.
The existing native worker, publication, parameter binding and Revision owners
remain authoritative. The final targeted correction routes unavailable ASW for
required epiScanpy cluster counts through the existing scoped parameter question,
retaining the failed scientific Run and exact accepted inputs. An explicit answer
continues the selected task without repeating ASW or calling a provider. The final
closeout authorizes one reviewed commit and normal push to `origin/main` after
focused verification. No generic optimizer, additional metric, DBSCAN/KNN selection
or iterative annotation is authorized. The
[guide](docs/guides/native-scatac-analysis.md) and
[report](../agent-data/acceptance/scientific-clustering-parameter-selection-2026-11-11/REPORT.md)
record candidate bounds, exact graph/representation provenance and verification.

# Scientific Execution Path Consolidation (2026-11-11)

The current architectural correction retains distinct mature native package APIs
without package priority. AI Research uses LLM interpretation/planning and exact
deterministic binding; Native Functions uses direct structured zero-provider calls.
Scanpy and epiScanpy neighbors/Leiden/UMAP and epiScanpy PCA, DPT, t-SNE, log1p
and normalize_total remain AI-plannable. Compose each method's actual scientific
prerequisites; never substitute incompatible package graphs or invent a DPT root.
The dedicated Agent build_cell_neighbors, cluster_cells, compute_cell_umap and PCA
execution/publication owners remain deleted. The historical DeterministicPlanner,
CLI option and runtime fallback are retired; preserve Planner and PlannerError.
EpiZoo retains its exact compact X_epizoo H5AD handoff to native consumers.
All development Sessions, Runs, Revisions and outputs are disposable, with no
compatibility requirement. Preserve fresh execution mechanisms, original datasets,
references, checkpoints, shared resources and independent acceptance evidence.
Identify actual storage boundaries before deleting disposable data.
Future ASW selection must evaluate the selected native function, compatible graph
and representation without package priority; explicit parameters take precedence.
No optimizer, generic Native Functions expansion, iterative annotation or Stage 3
is authorized. The [guide](docs/guides/native-scatac-analysis.md) and
[report](../agent-data/acceptance/scientific-execution-consolidation-2026-11-11/REPORT.md)
own current scope and bounded verification. The final minimal cleanup and Git
closeout authorizes one reviewed consolidation commit and normal push to
`origin/main` after focused verification. Earlier no-commit statements describe
the implementation stages. No automatic resolution selection, generic Native
Functions output changes or iterative annotation is authorized.
This direction supersedes older package-priority, planner and compatibility wording.

# Agent

The Final Dual-Mode and Scientific Binding Closeout authorizes one reviewed
consolidated commit and normal push to `origin/main`; the no-commit statements
below describe the preceding implementation stages. The
[closeout report](../agent-data/acceptance/dual-mode-binding-closeout-2026-11-11/REPORT.md)
owns the combined source review, scoped resource-library worker handoff, truthful
startup errors, genuine qualitative Firefox continuation and Git verification.
Native Functions remains zero-provider and all scientific execution/result owners
remain shared. Scientific Clustering Parameter Selection is a separate future
phase: explicit researcher and structured/result-edit values take precedence,
exact Revision continuation and unaffected upstream reuse remain required, and
automatic selection may apply only to unspecified parameters or explicit requests
to optimize. Record its method, criterion, selected value and actual native
execution; an internal metric does not establish a universal biological optimum.
No optimizer, adapter expansion, iterative annotation or Stage 3 is authorized here.

The General Scientific Binding Consolidation continues the uncommitted dual-mode
implementation. The [binding guide](docs/guides/scientific-binding.md) owns explicit
value grounding, scoped local questions and shared prepared-plan selection. The
[report](../agent-data/acceptance/general-scientific-binding-2026-11-11/REPORT.md) records
verification and limits. Structured selections outrank model proposals; original
source/result identities and scientific owners remain authoritative. Native
Functions stays zero-provider. No staging, commit, push, Stage 3 or optimizer is
authorized.

The separate Dual-Mode Architecture Consolidation request authorizes the current
uncommitted implementation. AI Research retains Stage 1/2 scientific methods,
planning, grounded responses and result-scoped interaction. Native Functions is a
structured zero-provider interface using the same Executor, native process owner,
RunStore, NativePublication, SessionTurn, Revision and downloads. A native Session
has independent explicit calls without conversational Interactions or model profiles.
The [native function guide](docs/guides/native-functions.md) owns the new interface;
the [implementation report](../agent-data/acceptance/dual-mode-2026-11-10/REPORT.md)
records current verification and limitations. Old chat-direct examples below are
historical; AI scientific method constraints and typed parameter owners remain.
No staging, commit or push is authorized. Stage 3 remains outside scope.

Stage 1 records the native SnapATAC2 matrix/Spectral workflow and supersedes
older fixed raw-QC recommendations. Current downstream method selection uses
the supported native APIs and their actual prerequisites without package priority;
EpiZoo remains a separate model capability. Uncalled single-sample fragments use documented
Otsu selection with all observed barcodes initially retained and explicit thresholds
respected. OrdMag is explicit only. Dedicated PCA execution and compatibility
readers are retired; native PCA remains available. The [native scATAC guide](docs/guides/native-scatac-analysis.md)
owns these methods. Stage 1 did not authorize Stage 2 work. The separate Stage 2
request authorizes deterministic interaction and structured parameter implementation
through the existing owners.
The [Stage 2 report](../agent-data/acceptance/scientific-results/archived-stage2-deterministic-interaction-report.md)
owns the bounded structured-selection, parameter-binding, Firefox/native evidence
and remaining limitations. Stage 1 scientific methods and CONDITIONAL GO remain
unchanged. Stage 2R-A is approved within its documented scope. The
[Stage 2R-B report](../agent-data/acceptance/scientific-results/stage2rb-results-2026-11-10/REPORT.md)
owns result-scoped parameter editing, exact Revision continuation, prepared-plan
reuse, real Firefox/native rerun evidence and the live follow-up rate-limit
limitation. The global parameter editor is retired. Combined Stage 2 changes
have passed final review within the documented bounded scope.

The [Stage 2 consolidated report](../agent-data/acceptance/scientific-results/stage2-consolidation-2026-11-10/REPORT.md)
owns the final response consolidation, active-code retirement audit and renewed
Firefox acceptance. Current questions use scientific_dialogue's grounded
response/review infrastructure, including structured clarification and execution
outcomes. The operational answer intents/renderer and custom selection/matrix
interaction executor are retired; historical acceptance readers remain read-only.
Exact UI choices and result edits retain deterministic binding. The user's
approved Git closeout authorizes one reviewed Stage 2 commit and normal push to
`origin/main`. Earlier no-commit statements in acceptance reports record the
pre-closeout stages. Dual-Mode Architecture Consolidation and Stage 3 are not
authorized by this closeout.

The [fresh PBMC10k acceptance](../agent-data/acceptance/scientific-results/pbmc10k-fresh-2026-11-09/REPORT.md)
retains **CONDITIONAL GO**: genuine Firefox/official OpenAI raw-to-MAESTRO
science and verified downloads are complete; that acceptance recorded numeric QC
plotting as a product gap. Its bounded corrections retain raw biological declarations,
prepare selected future native count sources, align interpretation schemas,
preserve pending intent on interpretation failure, isolate PCA through the
existing native execution owner, and deliver pinned native annotation evidence.
The independent GLUE evaluation remains outside Agent. The subsequent
[closeout](../agent-data/acceptance/scientific-results/pbmc10k-fresh-2026-11-09/closeout-2026-11-09/REPORT.md)
authorizes one reviewed commit and normal push; prior no-commit records describe
the acceptance stage. The [manual Web guide](docs/guides/manual-web-testing.md)
owns the separate researcher workspace and foreground startup/shutdown commands.

The subsequent [researcher-experience refinement](../agent-data/acceptance/scientific-results/researcher-refinement-2026-11-09/REPORT.md)
adds saved native QC figures, clearer result/download presentation and native LLM
conversation-language guidance. Finite offered choices submit their exact captured
identity through the existing typed continuation; temporary numbered-text mapping
is removed. The [Git closeout](../agent-data/acceptance/scientific-results/researcher-experience-git-closeout-2026-11-09/REPORT.md)
owns the final bounded review and submission. Accepted science and historical
evidence remain exact; PBMC10k remains **CONDITIONAL GO**.

The user's cell-type mapping/comparison retirement decision supersedes the ALO-1
and earlier product-comparison contracts below for current production behavior.
Agent retains native annotation, native reference-to-query label transfer,
clustering evaluation and other scientific analysis. Cell-type label renaming,
ontology enrichment, fixed prediction/reference label evaluation and post-annotation
CellMarker corroboration are retired. Original research inputs and independent
external benchmark evidence remain outside the product. The authorized disposable
development Sessions need no compatibility readers. See the
[retirement closeout](../agent-data/acceptance/scientific-results/cell-type-comparison-retirement-2026-11-08/REPORT.md)
for exact code/data ownership, cleanup, verification and limitations. No automatic
staging, commit or push is authorized by this task.

Agent is an autonomous AI agent for single-cell epigenomic / scATAC-seq
analysis. Existing EpiZoo and EpiAgent foundation models are scientific
backends to reuse, not models to reimplement inside the Agent. FMI-1 registers shared embedding extraction and unsupervised
fine-tuning for human EpiAgent and human or mouse EpiZoo. Exact trained model
publications can supply subsequent embedding runs.

FS-3C manages code-only EpiZoo and EpiAgent backend snapshots under
`third_party/epizoo/` and `third_party/epiagent/`. Scientific modules remain
upstream implementations with explicit source identities. The
[backend installation guide](docs/guides/backends.md) owns reproducible local
installation and optional dependencies; model/reference assets remain outside Git.
The [FMI-1 report](../agent-data/acceptance/foundation-model-integration/fmi-1/REPORT.md) records the bounded scientific and browser verification.

This is the detailed engineering contract and acceptance record. Start with
[README.md](README.md) for the overview and CLI examples. Current contracts
below take precedence over historical milestone scope and version statements.

The [documentation index](docs/README.md) links current operating guidance,
architecture owners and the physically organized historical records.

The [scientific storage guide](docs/guides/scientific-storage.md) records the FS-2
resource deployment, FS-3 development retirement, explicit EpiZoo location
configuration and fresh UAT workspace. FS-3B consolidates cleanup evidence under
`agent-data/acceptance/filesystem-cleanup/2026-10-21/`, groups compact historical
evidence by theme and milestone, and places the opt-in real-weight qualification
helper beside its tests. The [development guide](docs/guides/operating-and-development.md)
records file-placement and disposable-output cleanup conventions. These are
developer operating practices, not new scientific or user filesystem contracts.

[UA3.6.5-R7](docs/architecture/ua3.6.5-r7-agent-internal-state-lifecycle-simplification.md)
owns the current Session/lifecycle simplification. One Session is a persistent
research conversation; Interaction owns capture, intent, clarification and exact
display, SessionTurn owns scientific reservation/acceptance, RunStore owns execution,
and Revision owns exact accepted outputs and parentage. New clarifications do not
write SessionTurns. The retired `record_no_run_turn` writer is not a compatibility
requirement; existing nonexecution rows remain readable. Scientific reservation and
submitted interaction state are published atomically.

The lazily retained Session facade shares a bounded exact-byte decoded snapshot;
each interpretation still has its own scoped facade and model bundle. Full current
file bytes, checksum/shape/history validation on changes, atomic replace/fsync,
processing leases, generation CAS and scientific integrity remain authoritative.
A missing processing lease with no saved response is visible as interruption, never
automatic retry authority. Explicit Web recovery can finish saved presentation or
close an interrupted response, and cannot resume native science. Historical displayed
text is immutable. Browser-local recent Sessions do not enumerate server records;
cursor paging exposes earlier conversation. R4 sharing and R5/R6 scientific owners
remain unchanged. The linked record distinguishes real OpenRouter/native/browser
acceptance, simulated lifecycle tests and limitations. Older milestone requirements
for replaced Session mechanics are historical, not reasons to restore duplication.
Final R7 engineering review passed within the linked acceptance scope. The user's
final closeout instruction authorizes one reviewed R7 commit and normal push to
`origin/main`; earlier no-commit statements describe the pre-closeout stages.

The expanded R7 record also owns the Agent-wide architecture audit. A supported
operation with missing user files is an input prerequisite, not an unsupported
capability. Existing role requests may capture zero attachment candidates; exact
later upload associations continue the original objective through ordinary
planning. Empty candidate groups grant no execution or scientific authority.
Supplied structured inputs and selected accepted-result context retain their
existing bindings. Do not restore clarification-only SessionTurns or failed
planning Runs merely to request a file. Compound raw/reference declarations keep
their scientific owners. FS-3 retires the legacy capability-selection benchmark
experiments and their historical probe callers. Their accepted outcomes remain in
the historical records and reviewed Git history; current direct-v4 planning and
production `PlanningScope` remain maintained.

[UA3.6.5-R5](docs/architecture/ua3.6.5-r5-llm-agent-interface-scientific-interaction-redesign.md)
is implemented and has passed bounded acceptance and final engineering review.
The current interface projects
accepted facts with reviewed field meanings, generates cited natural prose and
validates references, comparison operands and evidence freshness before delivery.
Guidance generates its bounded candidate set in one call and binds it to the Registry. Numeric and
category scanning, whole-claim assembly and evidence-only answer recovery are
retired on this path. Historical displayed responses remain unchanged. Default
v4 planning selects tools directly from the Registry in one semantic planning
call; compilation, source binding, scientific validation and recovery remain
separate. Native scientific defaults are described without being treated as user
instructions. The linked record owns validation status and remaining limitations;
older milestone descriptions of the replaced mechanisms are historical.

[UA3.6.5-R6](docs/architecture/ua3.6.5-r6-agent-scientific-tools-integration-redesign.md)
implements the scientific integration simplification and has passed final
engineering review. AnnData owns input encodings; the annotation owner keeps
bounded storage safety and actual measurement/group/resource requirements.
Privacy sanitization belongs to downloads. MAESTRO executes once; new annotation
manifest schema 2 records native completion, exact source/group association,
label propagation and integrity, without runtime scientific replay. Accepted
schema-1 replay records remain read-only history; their old profiles, receipts
and downloads retain their identities. Unaccepted old publications cannot acquire
replay authority through the new verifier.

An explicitly selected accepted PCA-derived Leiden result can supply ordered
groups for annotation of the exact original count-file bytes. The small private
TSV projection follows recorded dependencies and checks ordered cells; equal
cell counts or filenames never establish correspondence. Historical EpiZoo
results without exact source-file identity cannot use this projection.
Direct annotation defaults to `X` at the owner when `count_slot` is omitted.
No default becomes a synthetic user instruction. ScientificResourceLibrary,
native algorithms, the Registry inventory, EpiZoo and the R5 planning/answer
architecture remain unchanged. The linked R6 record owns validation scope,
historical compatibility and remaining limitations.

The R6 cross-tool follow-up removes suffix-only admission from ordinary
H5AD/embedding/label consumers, and accepts bounded dense, CSR and CSC count
sources for pseudobulk. Feature manifests v2 describe actual storage and supplied
species/assembly declarations; they do not claim reference qualification.
Unique feature IDs remain required; equal coordinate intervals need not collapse
distinct features. Exact inspection-path outputs may carry a registered input
to its selected consumer without a new workflow or data transformation.
DA validates the supplied aggregate and experimental units without reopening
cell-level ancestry. New DA v2 publication checks verify native completion and
integrity without a second edgeR execution. Explicit independent edgeR tests and
version-aware feature/DA v1 readers remain. QC, selection, matrix and raw-source
conservation checks remain once per new publication, with accepted-authority
reuse preventing repeated upstream reconstruction. The linked record separates
the full boundary audit, changed workflows, measured calls and remaining limits.

## Raw scientific processing replacement

The [resource-selection correction](../agent-data/acceptance/raw-resource-selection/REPORT.md)
builds on `c19d1be5a7f78d64c9eae435fa830681bc43f4f3`. Raw language
interpretation captures user-quoted preferences; deterministic application binding
resolves components after native function selection. Genome-only import, separate
regions/gene annotation and accepted H5AD reuse do not require a complete raw
reference bundle. Exact component aliases and qualified ordered chromosome-size
identities prevent false ambiguity without equating different FASTA references.
The 455-contig and 194-contig hg38 references remain genuinely distinct; historical
resources, declarations and results stay exact. A final genuine Firefox/official
OpenAI request correctly preserves the objective at this reference clarification,
without a scientific Run or fabricated matrix. Native/component tests separately
cover genuine small science. Saved question prose is not replay authority.
Conda activation, including existing configured credentials, belongs to startup:
use the existing Conda launcher, not merely its Python executable. The report
separates the original startup failure, withdrawn backup-key workaround, corrected
startup, application defect and bounded final evidence. No staging, commit, push
or SRV-2C restart is performed.

The [raw scATAC guide](docs/guides/raw-scatac-processing.md) owns current native
processing. Chromap owns FASTQ mapping; the existing SnapATAC2 interface owns native
BAM extraction, direct fragments import, QC, filtering and region matrices. Both
research-task and native-function modes share Registry/Planner/Executor,
NativePublication, Session, RunStore and Revision. The seven former custom raw
execution registrations, source canonicalizers, independent scientific replay and
custom SQLite fragment counting are removed. Only bounded descriptive inspection,
necessary file adaptation/integrity and isolated read-only accepted legacy readers
remain. Native measurements/defaults are recorded honestly and do not inherit old
scientific profile identities.

Ordinary external-fragment tasks carry unknown input order into the existing native
interface, which selects SnapATAC2 sorting and records that Agent choice separately.
Explicit sorting kwargs prevail; direct native-function calls retain omitted native
defaults. Native BAM extraction guarantees barcode order. Import retention (200),
later filtering (1000 fragments / TSSe 5.0) and paired-insertion matrix defaults
remain native choices unless explicitly overridden. Imported and later selected
barcode populations are recorded separately; no source order detector, Agent sort
or duplicate scientific computation is introduced. The dated final-alignment
appendix in the replacement report owns alignment evidence and limitations.
The final closeout confirms function-scoped reference binding and independent native
returns for `inplace=False`. The post-download JSON error belongs to the external
acceptance helper's shallow conversion of immutable mappings; existing production
serialization, evidence delivery and accepted recovery pass without repeating science.

The [replacement report](../agent-data/acceptance/raw-intake-simplification/native-first/REPORT.md)
owns bounded native and genuine Firefox/official-OpenAI evidence, actual downloads,
historical preservation and remaining limitations. Earlier raw milestone execution
contracts are historical. The prior simplification report/evidence and paused SRV-2C
Session/cancelled Run remain intact. Final engineering closeout is **CONDITIONAL GO
within bounded scope**: 201 focused checks pass; 65 protected identities and legacy
downloads remain exact. The single final genuine Firefox/official-OpenAI request
chose a genome-only resource outside the fragment offers and stopped at clarification,
with no scientific Run or retry. No shared defect is established by that selection;
successful post-correction live planning/presentation remain unqualified.
Work builds on `5a358283fc54710e5d85e637224103fbf97580d6`. The user's final closeout
instruction authorizes one reviewed completion commit and normal push to
`origin/main`; earlier no-commit statements describe pre-closeout stages.
The full PBMC10k evaluation and SRV-2C are not restarted.

The [resource architecture consolidation](../agent-data/acceptance/raw-resource-selection/architecture-consolidation/REPORT.md)
removes Web raw bundle/default preselection and the remaining FASTQ whole-bundle
execution path. Existing component resolution supplies independent FASTA/whitelist
mapping inputs and function-scoped SnapATAC2 inputs. Mapped FASTA identity constrains
its downstream FAI; reference-free operations require no biological declarations.
Native packages retain parsing and scientific legality. Legacy raw declaration and
binding readers serve saved records only; retired composers are not restored.
Both distinct hg38 references, original scientific evidence and the paused SRV-2C
remain protected. The report owns verification, conservative inventory/cleanup and
bounded live-provider limitations. The final combined review retains CONDITIONAL GO.
The user's final closeout instruction authorizes one reviewed completion commit and
normal push to `origin/main`; earlier no-commit statements record pre-closeout stages.
SRV-2C remains unstarted by this closeout.

## Architecture and engineering rules

OPT-3A consolidates exact offered-result resolution and source-column binding in
their existing owners. Registry metadata identifies a column's dataset port;
bounded captured field offers contain names, never biological qualification.
Source-qualified declarations explicitly select that port's source and distinguish
offered fields from exact literal names; roles must agree. Canonical source order
also owns primary/current-file and embedding-suitability projections. Direct
prerequisite advice needs no capability candidate and uses the existing R5 review.
Historical replay does not reopen input files. Pending declarations are user
intent that may be corrected or explicitly made unknown, while captured sources,
operations and accepted authority stay protected. Existing guidance may explain
prerequisites before the first scientific result. An answered question or failed
typed continuation can carry only its exact pending reference; this grants no
execution/retry authority and does not turn its status into clarification.
Internal typed-binding failures remain distinct from model clarifications and
actual scientific-source refusals. Current scope and validation belong to the
[OPT-3A final convergence report](../agent-data/acceptance/ua3.6.5/uat-02/post-round2-opt-3a/final-convergence/REPORT.md)
and the R5/R7 follow-up records. OPT-3A is COMPLETE within its bounded scope:
1,222 final affected-domain tests pass; real source-field binding produces verified
Leiden/evaluation results and a checked download, and first-result prerequisite
advice is delivered without science or loss of pending intent. A confirmed accepted
parameter-evidence reader omission is fixed; saved historical failure text remains
exact. An optional post-result prose request failed at provider connection before
interpretation and was not retried. This is not universal provider/prose qualification.
Seven completion attempts cost $0.490968 additional key usage. OPT-3A was committed
and pushed by the user at `0d1fbca1fffd9ee4894df92bd2f8b205cabc6525`.

OPT-3B adds bounded `inspect_scATAC_fragments` through the existing Registry,
source-role, verification and evidence owners (25 registered tools). Inspection
uses the existing fragment parser without reference qualification and observes at
most 10,000 records; full encoded identities remain pinned. Distinct barcode
strings are not cells, and a TBI header never establishes source correspondence.
Inspection publishes no canonical fragments or downstream scientific authority.
Full adoption retains its existing reference and processing requirements.

ScientificResourceLibrary and private resource discovery project the exact
qualified QC parent into existing fragments/BAM InputSets. No new catalog,
qualification protocol or persistent readiness state is introduced. Selected
closure integrity, private Session scope and owner validation remain mandatory;
FASTQ whitelist/history and annotation/model-specific semantics remain distinct.
Annotation mismatch guidance identifies actual conflicting fields and does not
recommend changing references to repair incompatible measurement semantics.
Raw prerequisite replay validates typed bindings and missing requirements while
preserving saved question prose; current English wording is not historical
admission authority. The retired single-message wording adapter is removed.
The [OPT-3B report](../agent-data/acceptance/ua3.6.5/uat-02/post-round2-opt-3b/REPORT.md)
owns the original capability evidence and limitations. The subsequent
[clock closeout](../agent-data/acceptance/ua3.6.5/uat-02/post-round2-opt-3b/clock-closeout/REPORT.md)
records the execution-persistence correction and final verification. RunState
preserves actual timezone-aware UTC observations across clock corrections;
existing CAS, transitions, trace sequence/prefix and scientific integrity own
causality and publication. No historical timestamps are rewritten and rollback
grants no retry authority. The three previously blocked nodes now pass, and a
native verified DAG persists successfully across an actual host-clock reversal.
The [final contract closeout](../agent-data/acceptance/ua3.6.5/uat-02/post-round2-opt-3b/contract-closeout/REPORT.md)
resolves the remaining response/export failures: response tests check accepted
facts and effective thresholds; the shared export owner retains the public
`clustering_present` marker from validated selected-result methods for compact
and integrated H5AD. Original-data labels do not establish selected clustering.
All 129 compact qualification cases pass, including the five formerly blocked
cases and six earlier contract corrections, with complete restart assertions.
OPT-3B engineering is COMPLETE within this bounded scope. Host synchronization
still requires administrator follow-up before broader deployment; this is not
unrestricted scientific or operational qualification. Existing capability and
clock fixes are preserved. Changes remain unstaged and uncommitted; OPT-3C is
not authorized by this record.

OPT-3B was subsequently committed at `77e92af`; OPT-3C builds on that clean
baseline. OPT-3C projects Interaction-owned requested figures and composed
downloads through the existing Web result selector, artifact renderer and cache,
using exact published source references. Latest relevant requested output is the
default; explicit historical previews remain protected and never activate science.
Tab-scoped display conveniences preserve conversation, draft and result choice
across refresh; browser-local recent discovery remains shared. No new lifecycle,
result catalog or scientific authority is introduced. Accepted scientific status
remains separate from response preparation; an early cached result refreshes when
its exact saved response arrives. Pinned figure facts explicitly describe PNG
availability with the response, never browser transfer completion. Historical
displayed prose stays immutable, including an observed erroneous PNG-unavailability
statement. The [OPT-3C report](../agent-data/acceptance/ua3.6.5/uat-02/post-round2-opt-3c/REPORT.md)
records bounded engineering completion, real Firefox/source-preservation evidence,
the software-verified delivery-fact correction and its unqualified live-language
follow-up. Changes remain unstaged/uncommitted. The separate Researcher Pilot
Readiness Review, including host synchronization, is next and is not started here.

RPD-1 builds on committed OPT-3C `67775c3` with no commit/push authorization.
The [PCA guide](docs/guides/pca-analysis.md) owns the explicit `tfidf_l2`
preprocessing extension: installed scikit-learn TF-IDF with smoothed document
frequency and L2 cell normalization, followed by existing centered Scanpy PCA.
The default remains unchanged X. Transformed publications have distinct v2
identities; accepted v1 evidence retains its exact meaning. Numeric eligibility
is not biological suitability, and this representation is not Signac LSI.
No filtering, inferred normalization or source measurement replacement is added.
Registry choice metadata and the existing typed parameter owner bind user intent.
The [RPD-1 report](../agent-data/acceptance/researcher-pilot-demo/rpd-1/REPORT.md)
separates real Firefox/OpenRouter PBMC multi-turn work, genuine MAESTRO annotation,
segmented historical FASTQ/current downstream evidence and native EpiZoo technical
adaptation/inference. Short optimizer updates do not qualify biological transfer;
private CellMarker corroboration does not validate cell identities. Provider
explanation failures remain separate from accepted science. Demo and controlled
pilot conclusions are bounded by that report, not unrestricted deployment.

SWC-1 builds on `96aacb3647806354ff33cb97138b722745f01b74` with no commit/push
performed. The [raw scATAC guide](docs/guides/raw-scatac-processing.md) owns
operating prerequisites and the existing configurable streaming upload route.
The [SWC-1 report](../agent-data/acceptance/scientific-workflow-completion/swc-1/REPORT.md)
records genuine full FASTQ Firefox/OpenRouter processing into a 1,120 × 1,355,445
sparse cCRE H5AD, actual downloads, and a separate PCA/neighbors/Leiden/UMAP turn
without upstream rerun. Existing scientific algorithms remain unchanged. Registry
matrix ports, explicit downstream parameter admission, private upload discovery,
matrix download projection and same-step cooutput context are corrected in their
existing owners. Scalar cooutputs do not select files or create new scientific
authority; distinct matrices remain ambiguous. Original counts and axes survive
integrated export. Genuine BAM is NOT TESTED without a qualified input; combined
one-turn execution has simulated/scripted software evidence only. The report
separates live successes, observed failures, baseline test failures, historical
selection/alignment differences and prose limitations. No general biological,
arbitrary assay or unrestricted deployment qualification is implied.

SWC-1B completes genuine external BAM qualification on the same uncommitted
baseline. The [SWC-1B report](../agent-data/acceptance/scientific-workflow-completion/swc-1b/REPORT.md)
records the complete public 10x PBMC500 BAM through native Firefox upload and
standard OpenRouter planning, verified fragments/QC/selection and a downloaded
569 × 1,355,445 CSR integer cCRE H5AD. One later `inspect_scATAC` execution reuses
the exact accepted file after server restart; a preceding evidence-only answer
and the brief clarification requesting fresh inspection are retained separately.
No FASTQ or PCA/Leiden/UMAP rerun occurs. Shared BAM policy v2 uses POS/CIGAR
five-prime endpoints for overlapping/contained pairs and reciprocal TLEN without
an outer-span requirement. Exact v1 profiles and their strict historical readers
remain; new v1 execution is read-only. Registry dataset metadata also admits
published H5AD into existing inspection. Original data/references and SWC-1
evidence are preserved. New official GRCh38-2020-A resources use isolated
configuration. The report separates genuine science, simulated regression,
download concurrency limits and the pre-existing prompt-wording test failure.
This is bounded paired corrected-CB BAM readiness, not universal BAM or biological
qualification. No commit/push is performed; the next capability area is MAESTRO
annotation and qualified database evidence, not further raw-data optimization.

SWC-2 builds on `2691d8dd1a7113c280d82fc28199fa940339c3ee` without commit/push.
The [annotation guide](docs/guides/cell-type-annotation.md) owns the direct
MAESTRO region-count extension and optional registered
`corroborate_cell_type_annotation` operation (26 tools). Raw peak counts,
fragment-overlap counts and binary accessibility keep their actual meanings;
method-specific coordinates, history, grouping and resource requirements remain.
New source observations scope measurement metadata to its declared matrix slot;
an independently selected layer needs its own declaration. Historical observation
and scientific publication meanings remain readable and unchanged.

The existing CellMarker comparison and ScientificResourceLibrary provide separate,
signature-bound local reference evidence without modifying native labels or
recomputing MAESTRO. The [SWC-2 report](../agent-data/acceptance/scientific-workflow-completion/swc-2/REPORT.md)
separates real Firefox/OpenRouter combined/later corroboration, successful read-only
evidence answers, real SWC-1 cCRE native execution with a scripted plan, and simulated
regressions. It preserves initial context overflow and parameter-scope failures,
their corrections, and a provider-incomplete response. Original matrices, axes,
groups, historical outputs and production configuration remain intact. Human PBMC
reference support is not biological truth, subtype validation or universal input/
provider qualification. Missing CellMarker installation still requires operator
provisioning; no separate reference-upload continuation is claimed. SWC-3 is the
next proposed work unit, not started by this record.

SWC-2 Finalization retains this baseline and existing uncommitted work. The
[finalization report](../agent-data/acceptance/scientific-workflow-completion/swc-2/FINALIZATION-REPORT.md)
owns genuine unclustered-H5AD researcher acceptance: ordinary Firefox/OpenRouter
requests compose inspection, explicit Registry-selected TF-IDF/PCA, neighbors,
Leiden, native MAESTRO and CellMarker through existing owners. Exact clustered
artifacts bind original-file identity and ordered cells to annotation; qualified
supplied or selected accepted groups remain reusable. No fixed annotation pipeline
or UMAP is introduced. Operator resource discovery and execution share the scoped
ScientificResourceLibrary. Explicit PCA user choices prevail; its native default
remains unchanged X. New observation version 4 defers computable grouping to
planning; historical observations and displayed text keep their meanings.
The genuine 569-cell run publishes 13 groups, 553 assigned and 16 unassigned cells,
plus 233 pinned reference records. Downloads and later evidence answers reuse
acceptance without science. Bounded context omits automatic supplementary detail
before losing whole selected summaries; explicit detail remains bounded and exact.
The report preserves initial planning failures, unavailable completion prose and
historical wording limitations. This is bounded human PBMC workflow readiness,
not biological truth or universal provider qualification. No commit/push is
performed; SWC-3 is not started.

The [SWC-2 owner-contract closeout](../agent-data/acceptance/scientific-workflow-completion/swc-2/finalization/owner-contract-closeout/REPORT.md)
closes the final source-review defect: resolved direct annotation specifications
require a supported measurement before input preparation. Pending conversational
declarations remain nullable; reference matching and accepted historical readers
retain their existing meanings. Focused regressions and preserved-result reads
pass without native scientific reruns. No staging, commit or push is performed.

SWC-3 builds on `e88e9b6314b7f82c1e8ddf054e95ccb4bb0b19f0` without commit/push.
The [EpiZoo lifecycle guide](docs/guides/epizoo-model-lifecycle.md) owns versioned
zero-update initialization, automatic transfer assessment, native zero-shot,
independent `posttrain_epizoo_model` and trained-model inference (27 tools).
ScientificResourceLibrary remains the shared resource owner; qualified exact-pair
chains may be privately acquired from listed UCSC resources or explicitly installed.
The native mapping callback observes existing liftOver/retained-vocabulary overlaps;
it does not change mapping mathematics. Policy thresholds are provisional operational
preferences, never biological performance claims. Explicit valid preferences remain
respected, and unavailable assessment differs from measured low correspondence.

The [SWC-3 report](../agent-data/acceptance/scientific-workflow-completion/swc-3/REPORT.md)
separates genuine 16-cell danRer11 native initialization, 1,000 applied training
updates and both inference paths from live Firefox/OpenRouter composition and a
separate 100-update multi-turn continuation. Exact initialized-parent roles, accepted
matrix H5AD ports and source declarations support reuse through existing owners.
Strict checkpoint lineage, ordered axes and native preprocessing remain authoritative.
Model downloads include status, actual transfer evidence and exact companions;
old model publications and displayed prose retain their meanings. The report records
live planning/presentation failures, their bounded corrections, provider failures,
restart/download evidence and remaining limitations. Final live read-only prose
remains unqualified after `PROVIDER_COMPLETION_INCOMPLETE`; full conversational
closeout is not claimed. Execution does not qualify
biological convergence or unrestricted cross-species performance. No commit or push
is performed; inverse regulatory design and cross-capability review remain outside scope.

The [SWC-3 finalization](../agent-data/acceptance/scientific-workflow-completion/swc-3/finalization/REPORT.md)
closes the bounded review under Outcome B. Same-input continuation can retain exact
offered scientific declarations through the existing typed parameter owner; no new
memory or selection mechanism is added. Reports and answers share version-aware
fact ordering, and model summaries no longer fabricate temporary adaptation-spec
metadata for post-training. The 194 conversational/report and 94 lifecycle/authority
checks pass. Accepted Runs, revisions, model hashes and historical text are preserved.
Three targeted Firefox requests returned empty provider completions with
`length / max_output_tokens`; usage was unavailable. Live generated mapping prose,
the earlier attribution rejection and short-follow-up binding remain unqualified.
No provider configuration change, scientific rerun, staging, commit or push occurs.

CWC-1 assesses committed SWC-3 `722993d779817b533af47c57d2ed3d159946a932`
without staging, commit or push. Its
[readiness report](../agent-data/acceptance/cross-capability-workflow-completeness/cwc-1/REPORT.md)
owns the complete 27-tool inventory, genuine Firefox/OpenRouter replicated
pseudobulk/edgeR and clustering-evaluation acceptance, actual downloads and bounded
long-session follow-up. Shared typed declarations admit composed statistical intent;
explicit equal declarations may name multiple consumers, while undeclared fanout
and conflicting values remain invalid. The 32-declaration bound is shared with
persisted replay. Source roles, reviewed parameter metadata and exact supplied-input
diagnostics remain in their existing owners. Lossless provider-schema/cooutput
projection and whole parameter facts reduce duplication without changing accepted
identities or historical displayed text. Statistical H5AD exports reuse the shared
snapshot/privacy pipeline and confer no new scientific authority.

The [CWC-1 blocker closeout](../agent-data/acceptance/cross-capability-workflow-completeness/cwc-1/blocker-closeout/REPORT.md)
updates the decision to **CONDITIONAL GO** for controlled research use. Existing
typed declarations and roles now identify repeated operations by explicit source
and Registry dataset port. Admission and accepted-evidence attribution share the
same scope validator. Unqualified fanout, source substitution and conflicting
shared values remain invalid; historical single-operation meanings are preserved.

The existing prior-output binder permits an explicitly registered accepted file
and checksum through `accepted-file.v1`, pinning the accepted step, verification
and bytes. Only the transfer annotation port opts in here; this does not create
schema-2 publication authority or admit arbitrary uploads. Fixed Registry lineage
survives acceptance; unresolved lineage remains forbidden. The genuine Firefox
journey runs two EpiZoo embeddings and transfer, then independently evaluates fixed
predictions against later-uploaded held-out labels without upstream rerun. Native
metrics, downloads and a later complete evidence answer are checked. The 17/40
held-out agreement is not biological validation; compact context and occasional
withheld prose remain limitations. New initialization offers omit legacy training
choices while accepted historical readers remain. No science algorithm, resource
default, tool inventory, staging, commit or push changes.

The [CWC-1 final engineering closeout](../agent-data/acceptance/cross-capability-workflow-completeness/cwc-1/final-closeout/REPORT.md)
retains **CONDITIONAL GO** and ends CWC-1 development. Final review found no
material defect or confirmed redundancy requiring additional implementation changes;
existing final regression and genuine acceptance evidence remain applicable. The
user authorizes one reviewed completion commit and a normal push to `origin/main`.
Earlier no-commit statements describe the pre-closeout stages. Scientific,
biological and provider limitations remain unchanged; no next capability is started.

RSD-1 builds on `2d377eaa92a61bf9261e8ffbf9b386b04c06a121` without staging,
commit or push. The [regulatory sequence guide](docs/guides/regulatory-sequence-prediction.md)
owns native human DHS64 FASTA/direct-DNA/qualified BED prediction and independent
compatible-observation evaluation (29 Registry tools). ScientificResourceLibrary
owns the sequence predictor; released folds 0/1/3 and exact ordered metadata are
reused in an isolated TensorFlow CPU runtime. Continuous transformed DNase signal,
binary peak-call prediction, fold disagreement and experimental truth remain
distinct. Scientific owners reject silent truncation and unknown-base substitution.
Sequences have their own exact reusable ports and ordinary private downloads.
Owner-declared independent active publications may coexist without asserting
scientific correspondence; coupled historical publication rules remain unchanged.

The [RSD-1 report](../agent-data/acceptance/regulatory-sequence-design/rsd-1/REPORT.md)
separates native parity and genuine Firefox/OpenRouter acceptance from simulated
evaluation observations and contract tests. It preserves initial presentation and
selection failures, explicit saved-result recovery, checked downloads, historical
preview and missing-file continuation. Provider explanation availability remains
bounded. CPU qualification does not imply GPU, biological, universal tissue or
cross-assay qualification. RSD-2/3/4 and the Scientific Tool Ecosystem Integration
stage are not started.

RSD-2 builds on `e3c80514e2ffbaa85e098d8d0d7586199189c08f` without staging,
commit or push. The [optimization guide](docs/guides/regulatory-sequence-optimization.md)
owns independent native CREsted DeepPBMC editing of existing human DNA (30 tools).
Exactly 2,114 real A/C/G/T bases, seven PBMC conditions, native weighted-difference
objectives, explicit edit/protection intervals and actual final edit distance
remain model-specific. DHS64 is not a prerequisite or score source. The native
objective divides the weighted comparison sum by seven even for one comparison;
it penalizes increases, not absolute changes. Non-improving attempts and repeated
positions are reported honestly. No generation or custom search is introduced.

The [RSD-2 report](../agent-data/acceptance/regulatory-sequence-design/rsd-2/REPORT.md)
records four genuine Firefox/OpenRouter native paths (FASTA, selected-candidate
continuation with a changed target, direct DNA and exact minus-strand BED), actual
downloads, a complete final read-only explanation, preservation and restarts.
Native GPU trajectory parity and a slow explicit CPU qualification are distinct
from simulated regression. Shared sequence publication, source binding, scientific
resource and figure/download owners remain authoritative. New comparison evidence
includes exact scores and substitutions; historical outputs and displayed text
are unchanged, including an observed factor-seven explanation error. Initial
figure/export defects and acceptance-observation failures are retained separately.
CONDITIONAL GO is limited to authorized internal academic research with this
qualified model/runtime and documented prose limitations. The isolated resource
library preserves production defaults; CREsted redistribution/hosted rights and
biological efficacy are not established. RSD-3/4 and ecosystem integration remain
outside scope; no commit or push is performed.

RSD-2 normal deployment closeout installs the exact qualified DeepPBMC entry into
the existing `agent-data/resources/library` through `ScientificResourceLibrary.install`,
using its existing checkpoint, metadata and runtime in place. All ten earlier
entries remain unchanged. The ordinary operator configuration and launcher are
unchanged; `library-rsd-2` remains historical evidence, not a researcher prerequisite.
One genuine normal-launcher Firefox/OpenRouter request completes native optimization,
acceptance, generated explanation, figure rendering and seven checked downloads.
The appended RSD-2 report section owns this bounded CONDITIONAL GO, including the
initial provider transport failure and its preserved failed Interaction.
Authorized internal academic scope and the original licensing restrictions remain.

RSD-3 builds on `9cd9e41231fdbc8d4e9117e93617846257a0f015` without staging,
commit or push. The [generation guide](docs/guides/regulatory-sequence-generation.md)
owns native pretrained DNA-Diffusion sampling (31 Registry tools), its exact four
released conditions, 200-base synthetic candidates, count-preserving native
batching and bounded composition/diversity descriptors. Existing sequence ports,
scientific authority, evidence and downloads retain ownership; generation is an
independent peer of prediction and optimization. Seed, guidance, schedule, model
and runtime identity are recorded without promising biological activity or novelty.

The [RSD-3 report](../agent-data/acceptance/regulatory-sequence-design/rsd-3/REPORT.md)
records all-225-tensor loading proof, independent native/owner parity, remainder
counts, isolated supported Python 3.12 runtime, explicit CPU execution and native
cancellation. The exact qualified resource is installed in the normal library
through its existing install API, preserving all eleven prior entries. Two real
normal-launcher Firefox/OpenRouter requests produce 20 K562 and 5 HepG2 candidates,
eight checked downloads and preserved historical preview/restart. Direct native
DHS64 compatibility retains 200 real bases and 300 zero positions; it is not yet
qualified as a live conversational continuation. A read-only comparison review
received OpenRouter HTTP 402. Full RSD-3 closeout remains blocked pending provider
access and the outstanding live comparison, selected-sequence prediction and
unsupported-condition journeys. Initial unavailable prose, deterministic facts,
renderer correction and a baseline Web-test timeout remain explicit evidence.
No biological validation, unrestricted hosted/commercial rights, RSD-4 or ecosystem
integration is claimed. Earlier accepted records and operator settings are preserved.

The RSD-3 Qwen follow-up adds Alibaba Model Studio at the existing PlanningModel
factory boundary. The [Qwen guide](docs/guides/alibaba-qwen-provider.md) owns normal
Web profile selection and exact persistent credential steps through the existing
private Conda environment. Only assistant content is consumed; unchanged strict
schemas, shared planning/scientific/evidence/delivery owners and original profiles
remain authoritative. Genuine 31-tool planning and the normal Firefox saved-batch
comparison pass. The later prediction request fails before science with HTTP 403;
a bounded access diagnostic identifies `AccessDenied.Unpurchased`. The report's
separate Qwen section records this prerequisite, the remaining live prediction and
unsupported-condition checks, a causal overstatement in otherwise delivered
comparison prose, 302 passing regressions plus four reproduced baseline failures,
four checked downloads and exact historical preservation. At that checkpoint,
full RSD-3 closeout remained open pending restored provider access; no fallback, scientific workaround,
new credential system, staging, commit or push occurs.

The subsequent RSD-3 restored-access closeout completes both remaining genuine
Firefox/Qwen journeys after the user reports an account recharge. One minimal
access check succeeds with unchanged private configuration. One native CPU DHS64
prediction reuses the exact accepted 20 K562 sequences through scientific-authority
bindings, preserving 200 real bases and native 300-position zero padding. Four
prediction downloads match accepted delivery bytes. Unsupported pancreatic-beta
generation produces clarification with the four exact DNA-Diffusion conditions,
without a Run, new Revision or substitution. The existing shared response owner
now says sequence model rather than predictor for this model-neutral condition
failure. Historical messages remain exact across restart.

The appended report recommends closing RSD-3 as COMPLETE within its bounded
engineering and product scope, retaining CONDITIONAL GO for authorized internal
academic research. It preserves initial missing-citation withholding, a generated
continuous/peak-call confusion followed by a correct read-only explanation, the
earlier comparison overstatement and an existing concurrent-download 503 resolved
by a serial download. These are explicit provider/presentation limits, not changes
to accepted science. Existing successful evidence and four reproduced baseline
test failures are reused; no scientific algorithms, credentials, model resources,
historical provider identities, staging, commit, push or RSD-4 work change.

RSD-3 final engineering review passes within this accepted scope. The user accepts
the documented non-blocking limitations and authorizes one coherent completion
commit and a normal push to the existing tracked branch. Earlier no-commit and
blocked statements describe the preserved pre-closeout checkpoints. Source/native
integration, provider boundaries, staged-content hygiene and private-resource
preservation are reviewed without repeating successful scientific/provider
campaigns. The report's final engineering section owns the Git closeout evidence;
no RSD-4 or unrelated development is started.

RSD-4 builds on `7508a11c4440a007506536a2bea4a4392cd13420` without staging,
commit or push. The [scATAC regulatory sequence guide](docs/guides/scatac-regulatory-sequences.md)
owns the independent `prepare_scatac_regulatory_sequences` operation (32 tools):
descriptive accessibility, exact named features, accepted replicate DA and exact
reference DNA. Original peaks remain separate from real midpoint-expanded windows.
Accepted region continuation retains source evidence without reopening the original
matrix. Existing DNA ports, scientific resource/library, native DHS64/DeepPBMC,
publication, evidence and download owners remain authoritative. ATAC is not DNase
truth, supplied groups are not validated cell identities, and model improvement
is not enhancer validation. Known nonhuman genomic ancestry remains incompatible
with the qualified human models.

The [RSD-4 report](../agent-data/acceptance/regulatory-sequence-design/rsd-4/REPORT.md)
records genuine native grouped extraction, accepted mouse DA reuse, DHS64 and
constrained DeepPBMC, separately from actual Firefox/Qwen candidate preparation,
selected-DNA prediction and nine checked downloads. A confirmed inherited-source
parameter-repair defect is fixed in its existing owner; current H5AD offers no
longer misrepresent a matrix as a DNA source. Historical records remain readable.
The initial decision was **NO-GO for RSD-4 completion**: live accepted-region/window/design
composition was unqualified after preserved interpretation/binding failures;
an OpenRouter correction also returned HTTP 402 and was not retried there.
Native/scripted evidence does not substitute for the missing browser journey.
The focused completion review corrects general hyphenated numeric-quantity
admission while preserving saved rejection replay, clarifies original-file
candidates versus accepted results and producer-parameter retention, and shares
installed model metadata with guidance and its existing review. One further
normal Firefox/Qwen C/D attempt remains unqualified: C omits the extraction
declarations/source and fails at the owner before DeepPBMC; D is withheld for
missing evidence despite the supplied model metadata. No further paid retries,
provider-specific repairs or evidence-review bypass are introduced. The report's
focused-completion section owns these findings, regressions and preservation.
Existing successful results, failures, resources and source files are preserved.
The report owns regression, restart, cleanup and exact uncommitted state. No next
capability or broader deployment is authorized by this record.

The final shared-ownership closeout (report Section 14) recommends **RSD-4 COMPLETE
with bounded CONDITIONAL GO**. New v3/v4 compiled plans isolate shared output
destinations by stable step identity before fingerprinting; saved plans and
single-consumer paths retain their meanings. Numeric grounding shares whole-token
boundaries while saved rejected declarations retain historical replay. Common
Interpreter instructions distinguish installed-model applicability guidance from
unsupported biological inference; existing factual review remains mandatory.
One genuine official OpenAI/Firefox continuation verifies real 2,114-base reference
extraction, native constrained DeepPBMC optimization and 12 checked downloads.
One read-only model-condition question receives reviewed guidance without science
or automatic target substitution. Initial provider failures and partially withheld
completion prose remain recorded. This is qualified internal academic use, not
biological validation, universal language reliability or unrestricted deployment.
Historical outputs, resources, provider configuration and credentials are preserved.
No staging, commit, push, STE or next milestone is authorized or performed.

STE-1 builds on `abb796a4560ac5c2e02cd8a0562fe43a0a9fb879` without staging,
commit or push. The [motif accessibility guide](docs/guides/motif-accessibility.md)
owns `compute_motif_accessibility` (33 Registry tools), using isolated native
chromVAR 1.32.0 and motifmatchr 1.32.0 with independently identified genome and
JASPAR CORE resources. Ordinary dense/CSR/CSC H5AD counts, explicit layers,
insertion counts and original coordinate/axis meanings do not require dataset
certification, upstream adoption or EpiZoo qualification. Selected-source integrity
and actual method requirements remain authoritative. Registry-derived companion
declarations and exact-source metadata observations use existing owners.

The [STE-1 report](../agent-data/acceptance/scientific-tool-ecosystem/ste-1/REPORT.md)
records independent native full-PBMC agreement, genuine ordinary Firefox/OpenAI
execution on full and prepared-layer inputs, figures, checked downloads and
completed-result restart/history reuse without native reruns. The decision is
**CONDITIONAL GO** for controlled research use; generic clarification, literal
binding and incomplete provider follow-ups limit ordinary conversational readiness.
Final receipt serialization preserves the actual small motif cutoff and download
preparation omits private runtime sessionInfo. Earlier erroneous rounded receipt
values and initial downloads remain historical evidence, never corrected history.
Native undefined values remain explicit; descriptive motif accessibility is not
TF binding, expression, enrichment, causality or replicate-level significance.
Existing scientific/resource boundaries remain; STE-2 is not started.

The [STE-1 final closeout review](../agent-data/acceptance/scientific-tool-ecosystem/ste-1/closeout/REPORT.md)
supersedes that readiness decision with **Outcome B — BLOCKED / NOT READY**.
Shared typed parameter questions now preserve the objective and source before
planning; exact layer names bind without internal path syntax. Provider failures
before interpretation retain the exact pending question without retry authority.
Historical zero-cutoff evidence carries an explicit recording-defect explanation;
accepted bytes and historical displayed responses remain unchanged. Focused
regression and actual historical browser downloads pass, but the essential live
natural-answer continuation returned an empty incomplete provider response before
science. Its final acceptance is unverified, not CONDITIONAL GO. No staging,
commit or push is performed; STE-2 remains outside scope.

The subsequent [provider isolation](../agent-data/acceptance/scientific-tool-ecosystem/ste-1/closeout/provider-isolation/REPORT.md)
retains Outcome B. Official OpenAI completes a minimal strict JSON request but
returns empty incomplete responses for the recorded interpreter request, both
with its default budget and an explicit 32,768-token budget. The configured Qwen
provider completes that structured request, but its one live Web attempt omits
the necessary raw-count clarification and reaches an input-owner refusal of
transformed X before native R. No result is accepted. Interface completion and
scientific conversational readiness remain separate; no production code or
provider configuration correction is established by these observations.

The [shared-interface closeout](../agent-data/acceptance/scientific-tool-ecosystem/ste-1/closeout/shared-interface/REPORT.md)
supersedes the preceding blocked decisions with **Outcome A — READY**, bounded to
controlled research use. The shared schema compactor now also reuses short enum
domains: the recorded interpreter schema falls from 1,072 to 477 enum values,
preserving every tool/argument/source branch. Controlled ablation and an unchanged
official OpenAI profile establish the correction; output budgets and defaults
are unchanged. A Registry-owned optional parameter-prerequisite callable lets the
selected scientific owner ask for unresolved declarations before planning, even
when the model reports none. chromVAR reuses its execution declaration logic;
other tools keep their own requirements, and numeric/resource validation remains
at execution. No new readiness state or scientific algorithm is introduced.

The genuine Firefox journey clarifies the count slot/measurement, accepts the
natural raw_counts answer without reupload, executes native chromVAR once and
accepts one Revision. Eleven actual downloads, exact prior-small-result values,
ordinary-launcher restart and a subsequent reviewed read-only explanation pass.
Initial completion prose was withheld for an uncited finding and remains exact;
this is not universal prose reliability. The 147 focused and 499 affected tests
pass; 43 optional/native checks are skipped. Historical protected files and
scientific resources remain unchanged. The user authorizes one reviewed STE-1
completion commit and normal upstream push; earlier no-commit records describe
pre-closeout stages. STE-2 is not started by that record.

STE-2A builds on `931a87a74380d1093120aa46990ccd6da9f59d46` without staging,
commit or push. The [peak calling guide](docs/guides/macs3-peak-calling.md) owns
optional native MACS3 3.1.0 single-population FRAG calling (34 Registry tools).
Exact namespace/population, already-adjusted intervals, explicit effective genome
size/basis and unit-record `--max-count 1` semantics remain authoritative. Source
support is not independent fragment count. Experimental peaks use the existing
feature-reference representation and matrix owner; they are not shared references.
Producer-neutral binding reuses existing FASTQ/BAM/external verification and exact
genome identity without requiring the producer's original feature vocabulary.

The [STE-2A report](../agent-data/acceptance/scientific-tool-ecosystem/ste-2/REPORT.md)
records **COMPLETE / CONDITIONAL GO** for controlled research use. Independent
native full-PBMC calling and genuine Firefox calling agree on 61,359 peaks. The
ordinary multi-turn journey produces a 571-cell peak count matrix, explicit
TF-IDF/L2 PCA, neighbors, eight Leiden groups, UMAP and native chromVAR with 1,019
motifs. Twenty-one actual scientific downloads, normal-launcher restarts and a
complete read-only interpretation pass. Native undefined values remain NaN.
Exact uploaded genome bytes preserve the source's `hg38` declaration; no assembly
alias, contig renaming or chromVAR admission weakening is introduced.

Resource clarification retains explicitly selected accepted context with no new
upload. QC historical publication identity uses its recorded qualification and
original catalog closure, while new execution still needs current qualification.
Original identities and displayed failures remain unchanged. The report separates
native/browser evidence, simulated regressions, initial failures and resource/prose
limitations. This is not universal assay/species, biological, provider or deployment
qualification. No next capability, staging, commit or push is authorized here.

STE-2A finalization closes ordinary resource deployment on the same baseline.
The [finalization report](../agent-data/acceptance/scientific-tool-ecosystem/ste-2/finalization/REPORT.md)
owns the reviewed completion scope. ScientificResourceLibrary installation now
qualifies QC once and supplies exact closure-checked eligibility to ordinary Web
execution, without a second acceptance catalog. New library-qualified records
retain the installed resource ID; accepted legacy publications keep their original
qualification and closure. Selection and matrix reuse do not requalify completed QC.
The original 10x/GENCODE resource and its explicitly declared genome are installed
in place in the normal library, with all prior entries preserved. Optional exact
chromVAR genome selection retains assembly checks and introduces no aliases.
Genuine normal-launcher Firefox execution performs one new QC step on the accepted
original fragments; its tables and numerical summary equal the original result.
The explicitly requested TSS threshold of 2 is confirmed; the default remains 4.
The MACS3 genome-size constant retains its conventional, not sample-estimated,
meaning. The 331 affected-owner and 114 interface tests pass. Earlier provider planning refusal and
all historical science/text remain preserved. The user authorizes one reviewed
STE-2A completion commit and normal push; earlier no-commit statements describe
the pre-closeout stages. Controlled research limitations and scope exclusions
remain unchanged.

STE-NFI-0 builds on `bd5454e75cac2eeab8d2037ce265509421bb2123` without staging,
commit or push. The [native motif guide](docs/guides/native-motif-invocation.md)
describes fixed `motifmatchr::matchMotifs` dispatch (35 Registry tools), exact
conversational JSON kwargs and native matches publication through existing owners.
Ordered genomic peaks require no count measurement, positive-count filter or
chromVAR workflow. The [pilot report](../agent-data/acceptance/scientific-tool-ecosystem/ste-nfi-0/REPORT.md)
records exact full-data native parity and simulated integration checks separately
from genuine Firefox uploads and provider failures. Live interpretation captured
the function and kwargs but required coordinate grounding clarification; its
continuation timed out before science. No live accepted result, download or
accepted-result restart retrieval was achieved. Recommendation is **NO-GO for
ordinary researcher readiness** in that initial assessment. Existing credentials,
configuration, resources and historical results are preserved. Broader NFI and
STE-3 remain outside scope.

STE-NFI-0 bounded Web finalization supersedes that initial decision with
**COMPLETE / CONDITIONAL GO** for the documented matches workflow. Genuine
normal-launcher Firefox/Qwen interpretation and planning execute one native
matchMotifs step on the original PBMC peaks. Six actual downloads match accepted
bytes or existing privacy projections; matrix values and order match preserved
independent R evidence. Restart retrieval and a generated evidence-only follow-up
retain the exact Run/Revision without science. A reproduced omission in shared
download snapshot metadata now uses the delivered size/checksum for native-match
privacy projections; accepted source bytes remain unchanged. Initial unavailable
prose, earlier provider failures and an overbroad missing-file question requesting
the optional genome remain explicit limitations. Exact JSON kwargs and qualified
function/output scope remain required. The appended pilot report owns the evidence
and 132 passing focused delivery checks. No provider configuration change, repeat independent
native parity run, staging, commit, push or next capability is performed.

STE-NFI-0 final usability review adds individually grounded native argument members
through the existing Interpreter and parameter binder; explicit JSON remains
supported. Registry role offers expose required/optional status, and an empty
selection can request one dataset without an optional genome. Interpretation
schema factoring preserves complete declaration domains and reduces the measured
schema from 123,310 to 69,911 bytes. All 35 tools remain available. The report's
final review records genuine non-JSON Firefox/Qwen execution on 82,579 original
PBMC peaks with no cells or X matrix, six verified downloads, exact restart reuse
and a dataset-only missing-input question. Two preceding grounding failures remain
historical evidence; provider wording/prose reliability is bounded. The 177 final
binding tests pass; three detailed-planning size checks reproduce on the baseline
and remain documented debt. Existing native parity, historical science, private
configuration and resources are preserved. The final reviewed decision is COMPLETE
within scope / CONDITIONAL GO. The user authorizes one coherent reviewed commit
and normal push to origin/main; earlier no-commit statements describe prior stages.
No STE-NFI-1, STE-3 or broader native execution is started.

STE-NFI-1A builds on `f8ec12bde3a72a6d7e06f907cc584131e9fbb49d` without
staging, commit or push. The [native functions guide](docs/guides/native-functions.md)
owns package-level `run_chromvar` dispatch for computeExpectations,
getFragmentsPerPeak, getFragmentsPerSample and computeVariability (36 Registry
tools). Native functions are independent capabilities; complete scientific
workflows remain optional, demand-driven compositions. Existing Interpreter
members, typed sources, Compiler, RunStore and scientific authority remain the
owners. Exact accepted chromVAR scores have a reusable typed port; native
variability does not recompute motifs, backgrounds or deviations.

Registry-declared scientific delivery replaces the three duplicated native
package delivery modules. Existing private snapshots retain separate accepted
source and delivered-byte identities, bounded projection capacity and historical
artifact meanings. Shared process cancellation/completion mechanics do not change
native algorithms. Genomic coordinates and genome/motif resolution belong to
the existing sequence-reference owner, not the chromVAR workflow.

The [STE-NFI-1A report](../agent-data/acceptance/scientific-tool-ecosystem/ste-nfi-1a/REPORT.md)
records COMPLETE within bounded engineering scope / CONDITIONAL GO: genuine
native parity for all four functions, Firefox/Qwen expectations execution and
five checked downloads, exact scripted native accepted-score reuse, and restart
retrieval including six unchanged historical motifmatchr artifacts. Provider
continuation failures remain distinct from scripted selection and native science.
The 131 delivery/owner checks and four final process/projection checks pass;
three baseline detailed-planning size failures remain, with only 13 bytes of
inspection headroom. Source data, resources, configuration and historical records
remain preserved. Uninstalled toolkit APIs are proposals, not integrated
capabilities. No STE-NFI-1B/1C/1D or broader workflow is started.

STE-NFI-1A final architecture closeout retains that bounded decision. Review
corrects an accidentally removed MACS3 timing import and replaces worst-case
text-download reservations with measured snapshot growth under existing capacity
and size limits. Native scientific contracts and accepted artifacts stay exact.
The final affected suite passes 338 checks; only the three documented baseline
planning-size checks fail. Offline source review preserves strict duplicate-port
and unused-input rejection; valid explicit choices compile without source repair.
Five historical publications and 34 artifacts retain their delivery semantics,
and all 77 preserved Sessions remain byte-identical during closeout. The appended
[report](../agent-data/acceptance/scientific-tool-ecosystem/ste-nfi-1a/REPORT.md)
records source inventory, measured scaling debt and the unstarted STE-NFI-1B
recommendation. The user's final closeout instruction authorizes one coherent
reviewed completion commit and normal push to `origin/main`; earlier no-commit
statements describe the pre-closeout stages.

STE-NFI-1B builds on `b78e123b2e23ab56d16f434fd5cd85baac6b5cd9` without
staging, commit or push. The existing wire-v4 schema owner shares exactly
identical closed objects through standard local references, preserving complete
tool/port/source correlations and all 36 tools. Catalog prose, Interpretation,
parser, Compiler, scientific contracts and historical authority stay unchanged.
The four unchanged 80-KiB size tests pass at 72,924–80,733 combined bytes;
paired DA retains only 1,187 bytes of headroom. Exact schema expansion, positive
and negative validation, compiled plan identity and catalog round trips check
meaning independently of byte savings. The
[STE-NFI-1B report](../agent-data/acceptance/scientific-tool-ecosystem/ste-nfi-1b/REPORT.md)
records bounded metadata growth, genuine normal-launcher Firefox/Qwen inspection
with one successful detailed-planning call, and preservation of 831 pinned files.
An initial advisory misinterpretation and inaccurate generated execution prose
remain visible limitations. Nine broader regression failures reproduce without
the new factoring pass and remain explicit baseline debt. This is bounded shared
interface completion, not unlimited catalog growth or universal provider
qualification. New package integration and subsequent work are not started.

STE-NFI-1B final closeout reviews all eight paths and finds no material defect
requiring another implementation change. Exact source hashes retain the existing
138 focused passes, 849 broader passes and nine reproduced baseline failures;
the three capability-indexed PlanningScope cases remain separately unqualified.
The appended report records READY FOR COMMIT, preservation and authorized
closeout. The user authorizes one coherent completion commit and normal push to
`origin/main`; earlier unstaged/no-commit statements describe the review stage.
Future native batches must measure actual metadata and provider costs without
sacrificing scientific information to the project byte budget. STE-NFI-1C is
the next priority and is not started by this closeout.

STE-NFI-1C builds on `72044396227db5832cdb252b7001c037adbecf13`, initially with
source changes unstaged and uncommitted. Three package interfaces expose nine reviewed
native matrix functions: Signac 1.16.0, epiScanpy 0.4.0 and SnapATAC2 2.9.0.
The [native guide](docs/guides/native-functions.md) owns exact slots, native
defaults, method distinctions, isolated installation and unsupported object forms.
The existing native publication, Registry authority, source binding and declared
H5AD download owners remain authoritative. Scientific completion, generated
explanation and conversational reuse are distinct acceptance claims. The
[STE-NFI-1C report](../agent-data/acceptance/scientific-tool-ecosystem/ste-nfi-1c/REPORT.md)
records actual parity/Web evidence and the unchanged planning-budget failure.
The original partial assessment and pre-closeout no-commit restriction describe
that earlier stage. STE-NFI-1C finalization corrects signed `pp.log1p` admission,
preserves ordinary AnnData annotations/reductions, forwards bounded ordinary JSON
kwargs, and exposes installed chunk/thread/progress options. Adapter profiles no
longer depend on catalog membership; exact earlier profiles are read-only and
retain their accepted authority/delivery identities. No new function or workflow
is added. The appended report owns installed-API extension costs, fresh native
parity, historical retrieval, restarted Firefox downloads and regression evidence.
Engineering is complete within this bounded scope; overall Web coverage remains
PARTIAL. Genuine SnapATAC2 missing-file clarification succeeds, but uploaded-file
continuation and Signac-to-epiScanpy conversational reuse remain unqualified.
The unchanged 83,894-byte paired-DA fixture exceeds the 81,920-byte maintenance
budget; this is documented catalog growth, not a demonstrated provider hard limit.
The user's finalization instruction authorizes one reviewed completion commit and
normal push to `origin/main`. STE-NFI-1D and broader ecosystem work are not started.

STE-NFI-1D builds on `c219fabe94e4e8c0350c00936b906427e46a9d79`, with source
unstaged/uncommitted/unpushed. The [native guide](docs/guides/native-functions.md)
owns eleven additional native functions: epiScanpy normalization, Signac SVD,
SnapATAC2 UMAP/kNN/Leiden, four independent MACS3 bedGraph commands and two Cicero
connection/membership functions. Two package ToolSpecs bring the Registry to 41.
Existing execution, authority, accepted-source binding and shared delivery remain
sole owners. No full workflow or opaque native-object store is added.

Historical matrix profiles are optional for new packages and remain read-only
when present. Numeric admission follows the selected function's actual consumed
slots; retained unrelated X is not inferred counts. Exact axes, unchanged retained
values and finite computed results remain checked. Cicero 1.28.3 is installed in
an isolated locked runtime; existing environments and the official OpenAI default
are unchanged, with alternative profiles selectable.

The [STE-NFI-1D report](../agent-data/acceptance/scientific-tool-ecosystem/ste-nfi-1d/REPORT.md)
records interruption recovery without repeating accepted science, 16 retained
native parity cases, five genuine Firefox/OpenAI native executions, Cicero
accepted-table continuation and real PBMC epiScanpy-to-Signac continuation.
Fifteen browser artifacts match delivered identities; three Sessions remain exact
after restart. Historical delivery checks preserve six publications/37 artifacts.
The documented planning maintenance budget is 96 KiB for the expanded catalog,
not a provider limit; full source/port domains remain. CONDITIONAL GO is bounded
to these functions and evidence, not complete package or biological qualification.
ArchR, full Cicero estimation and pycisTopic object adapters remain unsupported;
independent generated explanations and broad provider coverage are unqualified.
The report retains failures, corrections, detailed coverage and test counts.
STE-NFI-1D final closeout corrects two demonstrated admission/metadata defects:
UMAP/kNN checks follow native `use_dims`, and omitted MACS3 bdgopt method means
native p2q, requiring negative-log10 p-values. Explicit earlier calls and accepted
publications remain unchanged. Sixty-three final focused checks and two tiny
independent native correction cases pass; prior parity/Web evidence is preserved.
The appended report retains the fixed-filename MACS3 delivery limitation and
confirms historical compatibility without scientific reruns. Engineering closeout
is COMPLETE within scope / CONDITIONAL GO for the qualified functions. The user's
final closeout instruction authorizes one reviewed completion commit and normal
push to `origin/main`; earlier unstaged/no-commit statements describe prior stages.
No next STE work unit is started.

STE-NFI-1E builds on `b484aeb89e4ff7fcf787c03b09d49ece61c593d9` without staging,
commit or push. The [native guide](docs/guides/native-functions.md) owns ten new
functions through epiScanpy, Scanpy and genuine Cicero CellDataSet adaptation;
43 Registry tools share existing execution, authority and delivery. Ordinary
native inputs need no dataset registration or measurement certificate. Native
packages own numerical validity; exact authorized sources, faithful conversion,
bounded execution and publication integrity remain Agent responsibilities.
Redundant native matrix/chromVAR/table checks and prerequisite callbacks are
removed at their owners. Binarized processed data gains no canonical raw-count
meaning. Historical profiles and typed declarations retain read-only meanings.

The [STE-NFI-1E report](../agent-data/acceptance/scientific-tool-ecosystem/ste-nfi-1e/REPORT.md)
records independent native parity, real PBMC PCA, three accepted Firefox/OpenAI
executions, exact epiScanpy-to-Scanpy reuse, native failures and restart/download
preservation. Cicero aggregation is genuine Web acceptance; later conversational
CDS reuse and missing-input handling remain unqualified. Six broad regression
failures reproduce at the starting commit; no whole-suite pass is claimed.
Safe CDS exchange represents exprs/pData/fData for selected functions, not arbitrary
fitted Monocle objects. ArchR and pycisTopic are not integrated. CONDITIONAL GO is
bounded to this evidence, not biological, full-package or universal provider
qualification. No next milestone is started.

STE-NFI-1E focused closeout restores the installed optional hg19 default only for
`estimate_distance_parameter`, with exact native-default evidence and no input
reference qualification. `run_cicero` still requires explicit chromosome lengths.
The existing local-source role list now includes both new dataset ports and the
Cicero chromosome-length port; this fixes a reproduced missing-file/upload-role
omission, without a new prerequisite mechanism. Logical summary fields retain
their type for native validation. The appended final review classifies the six
baseline assertions, distinguishes reuse of a PCA-containing H5AD from consumption
of its PCA embedding, and preserves original Web failures and accepted results.
Final closeout remains unstaged/uncommitted/unpushed; no next milestone is started.
Bounded engineering closeout is COMPLETE and ready for final commit review;
controlled-use qualification remains CONDITIONAL GO. The role/default fixes have
focused software/native evidence, not a new paid Firefox qualification claim.

STE-NFI-1F builds on `a18dae01f7ae8377866e9fc736861a3eca4f2477` without staging,
commit or push. The [native guide](docs/guides/native-functions.md) records 31
additional package-qualified functions (66 total; still 43 Registry tools) across
Scanpy, epiScanpy, SnapATAC2, chromVAR, Signac and MACS3. Native independent returns,
record arrays, interval categories and exact feature-subset positions retain their
scientific meaning. The existing input, execution, publication, privacy and download
owners remain authoritative. Historical matrix profiles stay read-only; source
bytes and displayed history are preserved. Four pinned graph dependencies extend
the isolated epiScanpy/Scanpy runtime without upgrading existing packages.
The [STE-NFI-1F report](../agent-data/acceptance/scientific-tool-ecosystem/ste-nfi-1f/REPORT.md)
owns direct native comparisons, regression results, genuine Firefox/OpenAI scope,
provider failures and unsupported object families. SnapATAC2 kmeans native failures
are not repaired or substituted; unavailable dependencies and object-heavy methods
remain unadvertised. No next phase, staging, commit or push is authorized here.

STE-NFI-1G builds on `5cf499409d660b300b504b5f340c58d9126d7f79`. Its pre-closeout
stages performed no staging, commit or push. The [native guide](docs/guides/native-functions.md) owns 69 native
functions across eight packages and 43 Registry tools: bdgdiff, getBackgroundPeaks
and Jaccard are new; motif scores/positions and corSparse Y are additional modes.
Existing native publication, source roles, scientific authority and delivery owners
retain exact inputs and mode-specific results. Historical profiles remain readable.
Function-qualified typed declarations preserve distinct native calls through the
same Interpreter/Planner/Compiler; task-selected functions use reviewed Registry
choices. No separate routing/execution system or provider workaround is added.
The [1G report](../agent-data/acceptance/scientific-tool-ecosystem/ste-nfi-1g/REPORT.md)
initially separated native parity, software tests and genuine five-turn science
with scripted plans from four real Firefox/OpenAI incomplete responses before
execution. At that stage live task composition, new-family delivery, natural-language
continuation and explanation remained unqualified. Provider settings/credentials and historical
scientific records are preserved. That initial readiness decision was engineering review with a live provider
qualification blocker; the later replacement evidence below supersedes it within
its bounded scope.
The bounded provider closeout in report section 11 adds two controlled API calls:
minimal strict JSON succeeds; a representative Interpreter request returns HTTP
200 with an already-empty incomplete response and explicit zero usage. The same
SDK request now retains HTTP metadata and distinguishes missing/null/zero usage.
The effective server budget and workload-specific failure trigger remain unknown;
provider settings and scientific owners are unchanged. No additional Firefox
qualification, staging, commit, push or next capability is performed.
The payload diagnosis in report section 12 is historical evidence: it isolated a
schema-associated failure without identifying the provider-side trigger. Section 13
supersedes that compaction design with one fixed typed Interpreter proposal schema
and one Registry-derived capability projection. All 43 tools, 69 native functions
and 164 offers remain discoverable; exact API/package names and verified Session
context expand descriptions without routing or granting authority. Existing typed
admission checks canonical identities, exact user values and function/source scopes;
the same Planner/Compiler/Executor and native scientific owners remain authoritative.
Combinatorial schema construction, enum factoring and duplicate parameter aliases
are removed, with no fallback protocol. Actual persisted readers remain necessary.
Accepted parameter evidence now follows the same function-qualified binding owner.
The complete production protocol succeeds in a bounded official OpenAI probe:
26,457 input tokens versus 44,910 previously. A genuine Firefox task completes
native PCA and a checked download. Its initially withheld explanation is preserved;
the corrected reader exposes its accepted summary after restart. A second explicit
native continuation completes provider generation but fails admission before science.
At that stage live continuation and generated explanation remained unqualified. Section 13 records
structural growth tests, regressions, preservation and bounded limitations; no
provider configuration change, science expansion, staging, commit, push or 1H work
is authorized by this record.

Report section 14 completes bounded integrated interaction acceptance. Genuine
Firefox/official OpenAI requests execute PCA/neighbors/Leiden/UMAP, reuse the exact
accepted PCA for neighbors, change neighbors from 12 to 15 without PCA rerun, and
deliver native motif positions plus six checked downloads. A separate missing-file
request captures the dataset prerequisite without a Run. A reviewed comparison
answer passes; task completion prose remains partial and native summaries can be
technical. The original unsaved rejection remains unknowable; a controlled failure
identifies a missing normalized function choice, correctly rejected by admission.
Shared instructions distinguish function choice, function scope and direct source
scope. Compiler binding excludes other functions' scalar sources. Prerequisite
advice and parameter continuation project one unambiguous function scope without
changing request inputs or granting execution authority; saved earlier questions
remain readable. Web failure labels distinguish pre-execution failure. One fixed
Interpreter schema, Registry and scientific/delivery owners remain; no science
algorithm or inventory changes occur in this closeout. Fourteen bounded submissions
observe 30 provider calls, including two connection failures. Exact historical
records, source bytes and accepted outputs survive restart. The recommendation is
CONDITIONAL GO for the demonstrated controlled research scope, not universal
provider/prose, biological or deployment qualification. The final engineering
review confirms COMPLETE within that bounded scope. The user's final closeout
instruction authorizes one coherent completion commit and a normal push to
`origin/main`. Earlier no-commit statements
record pre-closeout stages. The report's section 14.8 owns final review and Git
verification. STE-NFI-1H is not started.

STE-NFI-1H builds on `2b183dc4403cf448f1d76f5c3e0d62e00103231d`. Its implementation
and acceptance preceded the separately authorized final Git closeout.
The [native research-object guide](docs/guides/native-research-objects.md)
owns four ArchR 1.0.3 functions and monaLisa 1.16.0 sequence-bin enrichment,
bringing the inventory to 45 tools, 74 native functions and 183 parameter offers.
Exact accepted internal ArchR snapshots preserve native projects and companion
Arrows; arbitrary uploaded RDS/ZIP/H5AD does not grant project authority. Native
gene scores are accessibility estimates, not measured expression. monaLisa keeps
real sequences, supplied bins, motif identities and native SummarizedExperiment
statistics; it does not implement regulatory topic modeling. pycisTopic remains
uninstalled/unregistered because its internal-academic license does not establish
general hosted-service authorization. Existing infrastructure and fixed Interpreter
protocol remain authoritative. The [1H report](../agent-data/acceptance/scientific-tool-ecosystem/ste-nfi-1h/REPORT.md)
records bounded CONDITIONAL GO, independent/native/browser distinctions, failures
and recommendation A to end centralized integration. The shared active-publication
check respects owner-declared independence while validating exact historical
references; coupled source requirements remain. Explicit browser recovery activates
the saved inspection without native retry; historical failed prose stays exact.
Final closeout retains the one/two-sample ArchR boundary: existing named source
ports do not provide variable ordered sample collections, and the raw/FASTQ
collection mechanism is not interchangeable. No new source-binding framework is
introduced. The runtime lock also records the three exact supplemental R source
archives and installation order. Scientific execution and the fixed Interpreter
are unchanged by closeout; earlier native/browser evidence remains applicable.
The report's final-closeout section owns regression-failure dispositions,
preservation checks and the authorized completion commit/normal push outcome.
**STE-NFI centralized integration: CLOSED. STE-NFI-1H: COMPLETE within bounded
scope / CONDITIONAL GO for controlled researcher use.** Future integrations need
legitimate researcher demand, with all mature packages retaining equal status.
No 1I, RUA-1 or subsequent milestone is started or authorized by this closeout.

SRV-1B adds `compare_cell_annotations` (46 Registry tools) for general fixed
MAESTRO/supplied-label H5AD and independent H5AD/TSV/CSV comparison. Exact declared
library/cell keys replace neither source roles nor scientific correspondence with
filenames, row order or feature equality. Classification coverage includes missing
predictions; partition metrics have a distinct jointly labeled denominator. Native
MAESTRO composition and genuine per-cell RP marker figures reuse pinned sidecars;
activity is not measured RNA and marker evidence is dependent. Optional shared
UMAP views require exact original-source ancestry and ordered prediction cells;
native annotation ancestry is authenticated by its accepted manifest, never copied
metadata alone. New annotation figure projection markers preserve historical
bundles. Registry/source-field metadata supports atomic path/checksum dataset
ports and bounded candidate TSV/CSV header names without scientific qualification.
The [SRV-1B report](../agent-data/acceptance/scientific-results/srv-1b/REPORT.md)
owns software/native/browser distinctions and bounded completion. Primary Firefox
comparison uses the official OpenAI profile; its generated explanation was withheld
by existing semantic review and was not retried. Earlier binding/provider failures
remain separate observations. Production defaults and SRV-2B scientific files are
unchanged. Final source review rejects implicit table-index inference and scalar
H5AD label broadcasting, preserving exact per-cell identity and missing-label
semantics. Focused verification and read-only preservation checks pass. The user
authorizes one reviewed SRV-1B completion commit and normal push to `origin/main`;
earlier no-commit statements describe the pre-closeout stages. SRV-1B is bounded
engineering completion; broader SRV-1 visualization/explanation work remains open,
and the independent SRV-2C published-data benchmark is not started.

SRV-2C Phase 0 extends this same comparison with optional explicit prediction/reference
label mappings through ordinary conversation. Exact key/value spans, side-specific
rules, unchanged unspecified/missing labels, original metrics and harmonized
partition meanings stay with existing parameter, scientific publication, R5,
figure and download owners. No ontology, inferred equivalence, second comparison
engine or new Registry tool is introduced. New publications have a distinct science
profile; historical strict publications and deterministic reports remain readable
with their original identities. The
[Phase 0 checkpoint](../agent-data/acceptance/scientific-results/srv-2c/phase-0/REPORT.md)
separates software qualification, genuine official OpenAI/Firefox one-sided mapping,
checked downloads and a complete read-only explanation from failed live two-sided
continuations. Those failures include omitted source roles and malformed proposals;
bounded parser/rejection corrections do not qualify universal conversational
reliability. Original scientific data and accepted strict results are preserved.
The dated multi-turn addendum and final architecture review record the shared retained-field correction:
explicitly retained observation columns can restore their exact accepted registered
source roles through the captured Session candidates. Current explicit sources
prevail; filenames and cell counts never establish correspondence. Genuine Firefox
reference-only to two-sided many-to-one continuation now executes and produces checked
metrics, figures and downloads without re-upload. Final review replaces a lossy
tool/port dictionary with the existing full role list so repeated explicit sources
remain distinct. The same successful plan compiles and passes admission for both
historical requests #11/#12; no design cause for #11's Planner refusal is established.
One bounded official OpenAI/Firefox confirmation also executes strict-result to
two-sided mapping with #11's unchanged utterance. This does not erase the refusal or
attribute later planning success to the unrelated role-cardinality fix.
At the Phase 0 freeze, two-result completion context exceeded the then-existing
32 KiB R5 bound; each exact result remained readable. That separate limitation is
addressed by the SRV-1/R5 work below, without changing Phase 0 science.
The final decision is bounded CONDITIONAL GO for controlled explicit-mapping use
and a reviewed evaluation baseline, not universal provider or biological qualification.
The combined closeout confirms this bounded Phase 0 completion and authorizes one
dedicated reviewed implementation commit and normal push. Earlier no-commit records
describe the pre-closeout stages. The separate SRV-1/R5 context improvement follows
in its own work unit and commit; SRV-1 remains open. The full PBMC10k/SRV-2C
evaluation has not started.

The [SRV-1/R5 context report](../agent-data/acceptance/scientific-results/srv-1-r5-context/REPORT.md)
owns the focused multi-result explanation improvement. Completion summarizes this
Run's accepted results by default; retained historical results remain selectable,
and explicit comparisons retain exact older operands. Shared field definitions use
the existing meanings table without merging facts or sources. The 32 KiB evidence
budget is an organization preference, not a provider context-window claim. Bounded
necessary facts may exceed it; the complete language prompt/schema plus the existing
16 KiB answer allowance has a separate 1 MiB operational resource ceiling. Provider
capacity is not inferred from bytes; normal provider rejection remains distinct
from citation or semantic-review failure. The existing 128-field owner bound now
supplies each target's claim allowance rather than dividing 64 slots among results.
Requested detail, figure provenance and selected export contents retain priority.
The report separates deterministic larger-context dispatch from one genuine official
OpenAI/Firefox supported read-only answer with 26 exact citations and all five units
reviewed. Historical responses, source publications, algorithms and configuration
remain exact. This is bounded R5 closeout in its own commit; SRV-1 remains open.

All scientific capabilities have equal architectural status through existing
Registry, resource, execution, evidence and Web owners. Scientific applicability
remains method-specific; equal status never makes DHS64 and DeepPBMC scores or
contexts interchangeable. Select methods for scientific suitability and maturity,
not permanent architectural preference. Future qualified methods, including
EpiZooSeq sequence prediction, may extend or replace current choices while
preserving historical model, objective, assay, context and score meanings.
Generalize only for concrete scientific capabilities and consumers; do not build
a speculative universal model/plugin framework or parallel execution path.

```text
Planning → Orchestration → Scientific Tools → Foundation Models → Verified Output
```

These are functional areas, not five separate execution engines. Planning
produces an `AgentPlan`; orchestration owns validation and safe sequential
execution; registered tools wrap scientific algorithms and foundation models
where needed. Verification checks scientific results and artifacts. Persistence,
recovery, cancellation, trace, provenance, and auditability span this path.
Evidence, visualization, and deterministic reports compose verified results
post-run, outside `AgentPlan` and the scientific tool registry.

The development environment is a Linux server with an NVIDIA RTX 4090, 24 GB
VRAM, VS Code Remote SSH, Python, PyTorch, and Scanpy / AnnData.

- Never densify a complete scATAC-seq matrix or assume more than 24 GB GPU memory.
- Test on small datasets before full-scale execution.
- Preserve scientific correctness, accepted data, meaning and provenance rather
  than historical implementation structure. Simplify redundant contracts,
  validations and intermediate representations at their proper owner, including
  coordinated scientific input-interface changes when justified. Compatibility
  is an engineering choice: prefer a small reader, explicit version or bounded
  migration over permanent parallel implementations. Never silently reinterpret
  accepted evidence or destroy protected data; make any retired behavior explicit.
- Reuse validated scientific logic. Modify
  `src/agent/tools/models/epizoo.py` only for a verified bug or a clearly defined
  new capability.
- Expose each scientific capability as a reusable tool with explicit inputs,
  outputs, validation, lightweight results, and informative errors.
- Keep analyses reproducible; record checkpoints, execution parameters, and
  provenance. Never silently change batch size, device, dtype, truncation,
  model, or overwrite settings for recovery.
- Do not commit biological datasets or model checkpoints to Git.
- Fail closed on invalid contracts, ambiguity, corrupt artifacts, or unsupported
  provenance. Preserve exact cell/feature order where required; never silently
  align, drop, or relabel scientific inputs.
- Preserve scientifically supported conversational flexibility: answer useful
  supported parts with exact accepted-evidence attribution. Independent result
  facts do not imply compatible measurements or scientific correspondence;
  restrictions need a concrete correctness, compatibility or integrity basis.
  See the [UA3.6.4a dialogue closeout](docs/history/ua3.6.4a-scientific-dialogue-closeout.md).
- The immutable `ToolRegistry` is the executable allowlist. Providers receive no
  Python callables, filesystem access, or `RunStore` access. Arbitrary Python,
  shell, and user/planner-supplied R execution are prohibited in Agent plans;
  the registered DA tool uses repository-controlled pinned R scripts.
- Do not add workflow heuristics, first-match behavior, step-name inference,
  hidden step-order inference, generic input fanout, hidden scientific inference,
  or automatic workflow completion to resolve LLM ambiguity.


## Scientific resource acquisition and user continuation

The product goal is that researchers upload scientific data, describe an analysis,
answer necessary questions and receive verified, downloadable results with
multi-turn continuation. Missing resolvable declarations, resources, roles or files
should preserve the supported objective through existing typed prerequisites.
New registrations must bind explicitly without replacing captured inputs. The LLM
owns language interpretation; Agent owns typed admission, identity, compilation
and lineage; scientific owners own qualification and method-appropriate result
checks. Independent reconstruction is retained where scientifically necessary;
it is not a universal requirement to replay a completed native algorithm.
Internal authority records should not become manual user prerequisites where
existing owners can establish them. Validation must be necessary and proportionate.

The user authorizes acquiring reasonably necessary public scientific resources
and generating clearly labelled simulated fixtures for development and acceptance.
Prefer original providers and official releases. Record URL, publisher, release,
species/assembly, coordinate/barcode/processing semantics, acquisition date, exact
size, SHA-256, any published checksum, intended role and compatibility. Filenames
and user declarations do not establish scientific eligibility. Provision resources
outside Git and protected historical directories, using isolated configuration;
never silently replace resources or production defaults. Check free disk space,
stream bounded downloads with timeouts and integrity checks, and keep resource
consumption proportionate. Report a qualified identity and explicit deployment
step if a resource should become a production default.

Simulated inputs establish bounded software correctness, never biological
qualification, alignment or barcode-correction history, cell purity or production
reference compatibility. Report simulated, scripted-provider and real-data scopes
separately. For UA3.6.4b Work Unit A, new downloads are limited to 250 MiB per
dataset file and approximately 600 MiB cumulative; an essential larger resource
requires authorization. These acceptance limits are not permanent upload limits.

## Post-M18.2b — Conversational Context Projection & Chat-First UI

[Post-M18.2b](docs/history/post-m18.2b-conversational-context-chat-ui.md) extends the
existing interpreter dialogue projection with safe current-turn input
availability, opaque groups of cooutputs sharing one accepted scientific source,
and captured current/most-recently-created/previous-turn result scopes. The LLM
interprets language and selects an offered handle; Agent resolves it to exact
existing Revision/output identities after accepted-evidence checks. Independent
groups or subjects never resolve through first-match or step-order inference.
Input descriptions expose Registry expectations and shallow types, not values,
paths, scientific qualification or execution readiness.

The existing static browser becomes one column: chronological user/Agent bubbles,
composer, then expandable scientific details. Session/model/input controls,
polling, cancellation, evidence, artifacts, guidance, revision switching,
continuation, branching and refresh/restart retain their existing contracts.
Full identities remain available through details. No framework, upload or
execute-and-explain behavior is added. Planner/compiler/runtime, Registry,
scientific authority, scientific tools and M17.2 are unchanged. Validation and
the live-provider result are recorded in the linked contract. The software/UI
implementation, including safe supplied-input and result-context projection,
is accepted and closed at `854c895a07484167edfc796ad90a35c2c2e4054d`
(`Improve conversational context and chat UI`).

Software acceptance passes **636 relevant tests in 717.33 seconds**, exit 0,
with all 404 frozen source/test/static/resource files unchanged. Twelve native
Firefox read-only rich-UI checks pass over the preserved inspection without
providers, science or state writes. The fresh-Session live flow makes one Groq
interpreter call, which chooses `clarify / ambiguous_subject` despite safe supplied
input context; no execution occurs and both follow-ups remain unqualified.
No semantic retry or deterministic language repair follows. All 125 pre-existing
untracked evals, prior web state, operator configuration and input bytes remain
unchanged. Post-M18.2b software/UI acceptance passed. Accepted Post-M18.2c
diagnostics recover the exact provider-authored clarification and reproduce its
prompt/schema without a provider call. No demonstrated Agent defect or justified
production fix was found. The outcome is classified as provider-authored semantic
variability; the live Groq current-result/scientific-answer chain remains
unqualified. Agent does not override that semantic decision.

## Post-M18.1 — Typed Turn Admission Simplification

[Post-M18.1](docs/history/post-m18.1-typed-turn-admission.md) removes three generic
linguistic vetoes from new-science execution, scientific-answer admission and
guidance-answer admission. The typed interpreter decision owns generic language
intent. Registered targets, exact references, strict decision mechanics,
scientific contracts and evidence checks remain authoritative. A deliberately
wrong typed Execute is no longer rejected solely by a command-verb check;
provider intent accuracy requires separate qualification.

The shared command predicate remains for M17.2 candidate-selection evidence,
and the generic candidate-bypass guard remains intact. Prompts and decision
schemas are unchanged. Safe structured-input descriptors and uploads remain
deferred. M18 stays the closed accepted baseline at
`c01a076430e896cbc3a95389c2fe932c0c9f6d2d`; this is a separate follow-up.
Software acceptance passes **221 focused checks** and one relevant
application/dialogue regression of **492 tests in 584.66 seconds**, exit 0. An
isolated scripted R2 reaches admission with zero planning/science and no
Runs/Revisions. Existing evals, real web state and operator configuration remain
unchanged. Implementation is ready for review; changes are unstaged. No commit
or push is authorized by this record.

## Milestone 18.5 — Real interactive end-to-end acceptance

[M18.5](docs/history/m18.5-real-interactive-acceptance.md) validates the actual Firefox
browser and normal web/application path over the preserved real PBMC Next GEM
Session. Typed science, M17.2 guidance selection, evidence/report access,
generation-checked navigation and sibling branching pass. Five new selection
executions each run production and independent verification once; covered
upstream production/reconstruction remains zero. The corrected guided cases
preserve explicit flank evidence, with the earlier fixture defaults documented.

Refresh and a fresh server restore 39 conversation texts, nine revisions and
generation 13 without provider construction or science. Two scripted model
profiles remain isolated per turn. Duplicate retries, stale/tampered references,
browser cancellation and a separate deterministic interpretation-interruption
fixture pass. These are application/software results, not live-provider quality
or real scientific crash/recovery qualification. Preserved scientific artifacts
pass bounded invariance checks; only the existing Session envelope changes
through ordinary append/navigation. All 125 pre-existing untracked evals remain
unchanged.

The sole production fix makes presentation polling require captured interactive
profile metadata, so terminal legacy turns do not block the composer. Eleven
native browser lifecycle checks and 16 focused static tests pass. The single
full lightweight regression passes **4,868 tests, 83 skipped, seven warnings in
3,227.73 seconds**, exit 0, with all `RUN_*` gates disabled, no exclusions and
all 402 frozen source/test/static/resource files unchanged. Scientific contracts,
Planner/compiler/preflight, authority/evidence owners, Registry and EpiZoo are
unchanged. M18.5 passes and M18 is ready to close within this scope after review;
the browser fix and documentation remain unstaged, with no commit/push performed.

## Milestone 18.4 — Rich scientific interaction

[M18.4](docs/history/m18.4-rich-scientific-interaction.md) exposes rich revision views,
existing generation-checked switching/continuation, accepted evidence and reviewed
annotation/QC details, pinned artifact delivery, and persisted guidance cards
through the interactive facade and existing static browser. Guidance clicks issue
ordinary interpreted selection commands through unchanged M17.2 and the Planner.
Switching an earlier revision and executing creates an ordinary child; no branch
object or historical mutation exists. Reads reconstruct no science or history.

New display metadata distinguishes captured base, actual scientific targets and
created results; historical displays remain exact. Unsafe evidence whole fields
are explicitly omitted. PNG delivery preserves pinned bytes under closed format
bounds. Report delivery labels a bounded safe accepted-evidence projection with
distinct original-report and delivered-content digests; raw Markdown paths are
withheld. HTTP invokes only facade operations. Planner, scientific authority,
evidence owners, Registry, scientific algorithms and M17.2 remain unchanged.
Validation and limitations are in the linked record. Full regression remains
M18.5 work; this record does not authorize commit or push.

## Milestone 18.3 — Basic interactive web application

[M18.3](docs/history/m18.3-basic-web-application.md) exposes the accepted interactive
facade through optional FastAPI, same-origin static HTML/CSS/JavaScript, and
polling. Operator configuration owns workspace, existing model profiles/factories,
default model and named structured scientific input sets. Browsers receive safe
IDs/labels and persisted client views, never paths, credentials or executable plans.

A bounded local executor invokes synchronous facade submissions independently
of browser connections. Its transient receipts are not a durable queue; Agent
Session/run state remains authoritative. Completed retries and refresh/reopen
never replay providers or science. The sole facade addition is read-only
`validate_submission`, sharing existing admission checks without reserving work
or changing idempotency/presentation. Existing cooperative cancellation is reused.
Planner, Registry, scientific owners, authority, evidence and M17.2 are unchanged.
Rich artifacts, guidance/revision controls and full closeout remain deferred.
Validation and review readiness are recorded in the linked contract; no commit
or push is authorized by this record.

## Milestone 18.2 — Transport-independent interactive boundary

[M18.2](docs/history/m18.2-interactive-application-boundary.md) adds
`InteractiveAgentApplication`, bounded client views, empty-session interaction
admission, immutable Session-owned submission/display records, local per-turn
processing leases, status projections, and exact operator-admitted model choices.
Each turn uses its own profile/application bundle across interpreter, answerer,
output selection and existing Planner. Choices never become scientific Revision
state. Stored presentation is history, never evidence or executable authority.

Empty first execution uses the existing interpreter, actual-plan output selection,
semantic compiler, preflight and runtime. Historical presentation reads/retries
invoke no provider; missing legacy display is explicit. Recovery is bounded and
explicit. Artifact references expose no paths; resolution checks accepted
presentation bytes, with no scientific reconstruction. Scientific contracts,
Registry, authority, EpiZoo and M17.2 guidance handoff remain unchanged.
HTTP/frontend/dependencies and full regression remain deferred to later M18
stages. Implementation/acceptance status is recorded in the linked contract;
no M18.2 commit or push is authorized by this record.

## Milestone 15.6 — Real multi-turn scientific acceptance

[M15.6](docs/history/m15.6-real-multiturn-closeout.md) exercises the preserved accepted
human PBMC canonical fragments/QC/selection/matrix chain through normal session
turns: clarification, TSS 4→5 selection/matrix update, fresh-process questions,
rollback, TSS 4→6 selection-only branch, matrix-only continuation and provenance.
All four revisions survive independent processes with exact explicit bindings.
Covered upstream production/reconstruction is zero; each new selection/matrix
runs its normal production and independent verification once. Answers/navigation
run zero science, and selection-only state exposes no historical matrix.

Bounded failed-turn, stale-completion and corrupt-copy checks pass. All 853
pre-existing source files (19,787,638,077 bytes), 352 source/test Python files and
127 historical eval files remain unchanged. No production fix or new architecture
is needed. Scripted interpreter/Planner responses isolate application/scientific
acceptance; live-provider language quality is not qualified. Full lightweight
regression passes **4,480 tests, 83 skipped, 7 warnings in 2,849.54 seconds**,
exit 0, all `RUN_*` gates disabled, no exclusions, with all 352 source/test Python
files unchanged. M15 is ready to close within this bounded acceptance scope.
Registry remains 23, EpiZoo and scientific contracts are unchanged. Acceptance
is ready for review; nothing is staged, committed or pushed.

## Milestone 15.5 — Evidence-grounded conversational responses

[M15.5](docs/history/m15.5-conversational-responses.md) adds a bounded `Answer` decision,
read-only `sessions.answer`, reviewed `TurnResponseFacts`, and deterministic text
on the high-level interaction interface. Facts come from exact session revisions,
accepted run/step anchors, resolved arguments, prior-output bindings and traces.
Verification answers additionally check pinned evidence-file digests. No prose
becomes authority; no transcript or arbitrary artifact content supplies facts.

The initial response profile covers canonical fragments/QC/selection/matrix state,
parameters, exact revision comparison, execution/reuse and bounded provenance.
Parent and previously active remain distinct. Selection-only revisions have no
active matrix. Answers/navigation/clarification invoke no scientific production
or owner reconstruction. Historical owner-call totals are explicitly unknown;
absence of an upstream production step is not proof of avoided reconstruction.
Rendering uses no additional LLM. Broader biology/marker interpretation remains
deferred. Scientific contracts, authority schemas and Registry (23) are unchanged.
M15.5 is accepted at `b82515d0fac5f778f8360f766a72241df654f502`; M15.6 above
records the subsequent real multi-turn acceptance.

## Milestone 15.2 — Durable analysis session foundation

[M15.2](docs/history/m15.2-analysis-sessions.md) adds an explicit, application-level
`ResearchAgentApplication.sessions` API for durable session identity, immutable
analysis revisions, turn/run linkage, generation-checked activation and navigation.
These are navigation records, never scientific authority or executable prior-run
inputs. One-shot calls do not create session state. Session recovery/navigation
perform no production or owner reconstruction; unfinished presentation completion
is a separate explicit operation using the existing application contracts.
Planner, AgentRequest, scientific RunStore, tools, owners and EpiZoo are unchanged.
Implementation and focused acceptance are ready for review; no M15.2 commit/push.
The originating-run-only limitation is extended explicitly by M15.3 below.

## Milestone 15.3 — Exact prior outputs and structured active context

[M15.3](docs/history/m15.3-prior-output-binding.md) adds opt-in scoped-v4 active context,
fingerprinted `PriorOutputRef` inputs, and import of exact accepted schema-2
scientific authority into execution/recovery. Logical handles expose no historical
paths, run IDs, hashes or authority payloads to providers. Compatibility and
integrity remain owned by existing semantic/scientific contracts. Weak authority
and unsupported role lineage fail closed. `StepOutputRef` stays intra-plan.

Revisions may explicitly select new outputs plus retained captured-base outputs
across runs; stale downstream lineage is rejected before activation. No implicit
inheritance or downstream completion is introduced. Navigation stays zero-science;
generation-checked activation and one-shot APIs remain. Scientific algorithms,
public tool contracts and EpiZoo are unchanged. No commit/push or M15.4 work.

## Milestone 15.4 — Typed intent deltas and bounded navigation

[M15.4](docs/history/m15.4-intent-deltas.md) adds opt-in `sessions.respond` with typed
Execute/Navigate/Clarify decisions. Initial editable science is the accepted
QC-selection path, optionally rebuilding its canonical matrix. New numeric
operands require exact current-utterance command evidence; unchanged parameters
come from persisted accepted arguments and existing registry contracts validate
results. The existing scoped Planner and M15.3 binding/authority path execute
all science. No numerical guesses, graph diff, or implicit matrix maintenance.

Captured metadata and admitted intent are immutable session interaction records.
Parent and previous-active remain distinct; ambiguous previous/earlier navigation
clarifies. Navigation/clarification perform no science, integrity or presentation.
Explicit retention excludes stale descendants, and M15.2 generation checks retain
stale children without replacing newer state. One-shot APIs, all 23 scientific
tools, authority schemas and EpiZoo are unchanged. M15.5 above now adds bounded
state/result responses; broad biological interpretation remains deferred.

## Primary nuclear analysis scope

Direct MAESTRO annotation is an explicit exception to this preprocessing scope:
[UA3.6.5-R3](docs/history/ua3.6.5-r3-native-tool-first-simplification.md) admits the
unchanged supplied peak axis to native Enhanced RP and records unmatched names
and zero native transcript weights. No aliases are repaired and no counts are
discarded. A QC chromosome reference is optional for annotation; when supplied,
known exact contig bounds still apply. Missing bounds are not independently
qualified. Fragment/QC/matrix production retains the primary-nuclear scope below.
Reference reuse checks scientific bytes; provisioning owns applicable source-use
conditions. Incidental annotation implementation hashes do not determine reference
usability; scientific result authority remains unchanged.

[UA3.6.5-R4](docs/architecture/ua3.6.5-r4-unified-scientific-resource-library.md) supersedes
the application resource-promotion workflow with one configured filesystem library.
Operator installation or explicit user sharing admits common references once;
ordinary discovery uses immutable identities and selected-file integrity checks.
Shared uploaded reference components become durable library-owned copies. Legacy
deployment records are read-only and excluded from current discovery; inline model
catalogs are retired. Task uploads and experimental feature bindings remain private. Source-use assessment
belongs to provisioning, with internal laboratory computation distinguished from
reference-file redistribution or unrestricted hosted/commercial use. Historical
resource records remain readable; retired promotion writers are not restored.

The project default target is the declared species/assembly's canonical primary
nuclear chromosomes, including primary sex chromosomes where present. Mitochondrial,
unplaced/unlocalized, alternate/random and other scaffold contigs are excluded.
Never infer classification from names alone or repair chromosome aliases.

M14.8 introduces the shared neutral `primary-nuclear-contigs.v1` reference-layer
scope, using the existing QC owner's complete ordered classification model. New
neutral fragment workflows explicitly prepare and admit this scope through
`prepare_primary_fragments` and `import_primary_fragments`. Retained records are
byte-preserved, source-to-prepared conservation is verified, and preparation
lineage remains bound through fragment/matrix authority and recovery. Target
features must all lie within the same scope; counting and feature order are unchanged.

Accepted legacy human/mouse public contracts and unscoped historical neutral
artifacts retain their exact identities and semantics; they are not silently
migrated or reclassified. Historical full-FAI fragment admission is not a claim
of primary-nuclear filtering. Future neutral raw producers should reuse this
scope; M14.9 adds data-layer neutral BAM production. M14.10 adds qualified
generic QC/TSS resource admission to shared QC/selection. Arbitrary-species
FASTQ and neutral BAM public production wiring remain deferred. See the
[M14.8 implementation and acceptance record](docs/history/m14.8-real-macaque-fragment-matrix.md).

## Milestone 14.11 — Real macaque unified preprocessing acceptance

[M14.11](docs/history/m14.11-real-macaque-qc.md) successfully executes the existing
public QC → selection → neutral matrix path on preserved Macaca fascicularis
(taxonomy 9541), macFas5 primary fragments. Official Ensembl release 100 source
provenance, the already-qualified M14.8 alias table and independent complete
transcript reconstruction qualify 37,316 TSS sites under the unchanged M14.10
resource boundary. The 3,220 observed barcodes have median QC depth 2,589 and
median TSS enrichment 9.42. Frozen permissive acceptance-only criteria (depth
≥1 and defined TSS enrichment ≥1) retain all 3,220; these are not calibrated
quality thresholds or species defaults. Calling stays `none/not_assessed`.

The shared engine publishes a verified 3,220 × 615,873 int64 CSR with 6,913,545
nonzeros. All 331 shared historical cells match every sparse value exactly;
the other 2,889 rows are covered by the existing independent matrix verifier.
Fresh-process terminal recovery executes zero instrumented science and preserves
all 15 persisted application files. No production source, contracts, tests or
EpiZoo files change; Registry remains 23. The unchanged M14.10 regression remains
applicable. This establishes bounded real macaque unified preprocessing, not
cell-purity, threshold calibration, arbitrary-species FASTQ or universal biological
generalization. Acceptance evidence is ready for review; no M14.11 commit/push.

## Milestone 14.10 — Generic QC reference and shared QC integration

[M14.10](docs/history/m14.10-generic-qc.md) adds qualified normalized
generic TSS-reference admission to the existing QC/selection owners and shared
QC-selected neutral matrix construction. Legacy reference/artifact/profile
identities remain unchanged; Registry stays 23. Production normalized resources
require independent source/semantics qualification and operator catalog
admission. No generic raw annotation parser, threshold calibration or new
scientific engine is introduced. Real arbitrary-species QC acceptance remains
pending suitable qualified resources; software validation is recorded in the
linked milestone.

Final software acceptance passes **4,335 tests, 83 skipped, 7 warnings in
1,564.61 s** (exit 0), with all `RUN_*` gates disabled, no exclusions, and all
334 source/test Python files unchanged during execution. The final focused
suite passes 179 tests. Baseline/current human and mouse checks each preserve
all 30 generated files and public results byte-for-byte. Real arbitrary-species
QC biology remains unqualified pending the exact reviewed resources above.
M14.10 was accepted, committed and pushed at
`6e8b575b3a17e5c0469030ddca6d1a4e980b7a6b`. M14.11 above supplies the bounded
real macaque acceptance that remained deferred at this software checkpoint.

## Milestone 14.9 — Neutral BAM fragment producer

[M14.9](docs/history/m14.9-neutral-bam-fragments.md) introduces data-layer
`neutral_bam.prepare_neutral_bam_fragments` with exact `neutral-bam-inputs.v1`
source/species/taxonomy/assembly/reference/library declarations and mandatory
`primary-nuclear-contigs.v1`. It reuses the accepted BAM decoder, paired-record
producer and independent reconstruction. The distinct profile
`agent-cb-paired-atac.primary-neutral.v1` preserves legacy human/mouse profile
bytes and behavior. No second BAM science engine or M10 public target-readiness
change is introduced.

Normal `scatac-fragments.v2` output composes with public
`build_scATAC_cell_by_features`, exact explicit cells and neutral features through
producer qualification dispatch; counting is unchanged. Malformed records fail
before primary-scope exclusion. No index/sorting is required; an optional supplied
index is bound and checked against sequential decoding. Neutral source/reference/
scope/index mutation invalidates authority reuse. Existing operation-local proof,
schema-2 authority and publication/recovery mechanisms are reused; standalone
recovery without accepted authority remains deep.

Registry stays 23. Neutral BAM producer public wiring, real large BAM biological
acceptance, arbitrary-species FASTQ/QC/TSS/calling and new barcode chemistries
remain deferred. See the linked contract for the exact declaration, bounded
acceptance and validation record. M14.9 is accepted; closeout review authorizes
commit and push. No next milestone has begun.

Final acceptance: 65 neutral tests plus 121 existing raw-BAM tests pass; the
pre-header-hardening domain run passes 1,342 with 27 skipped. The final full
lightweight suite passes **4,311 tests, 83 skipped, 7 warnings in 1,516.40 s**
(exit 0), with all RUN_* gates disabled, no test exclusions, and all 331 frozen
source/test Python files unchanged. Preserved tiny acceptance passes two checks;
fresh-process public matrix recovery executes zero science and preserves the
RunStore. This qualifies software/synthetic behavior, not real-BAM biology.

## UA3.6.5-R2A — Historical generic cell embedding acceptance

The [R2A record](docs/history/ua3.6.5-r2a-generic-cell-embedding.md) preserves the
acceptance of the now-retired dedicated `pca_embed_cells` execution/publication
owner and its downstream contracts. Its historical defaults and version readers
are not current execution instructions. Current PCA and downstream work use the
registered native package functions described in the [PCA guide](docs/guides/pca-analysis.md)
and [scATAC guide](docs/guides/native-scatac-analysis.md).
Exact representation, parameter and ordered-axis provenance remain required.
EpiZoo retains its own model/resource requirements; a failure never authorizes
an automatic switch to another scientific method. The linked record retains
its original validation, Git closeout and provider-quality limitations.

## Current scientific tool inventory

`build_default_tool_registry()` in `src/agent/orchestration/registry.py` owns the
current inventory: 34 entries, of which 33 are AI-plannable. The independent
`invoke_native_function` entry serves Native Functions with zero provider calls.
Derive future inventories and function/parameter offers from the Registry rather
than treating this snapshot as a permanent count constraint.

| Current interfaces | Scientific purpose |
| --- | --- |
| `run_scanpy`, `run_episcanpy`, `run_snapatac2` | Native preprocessing, reductions, neighbors, clustering and visualization with each selected API's actual prerequisites and parameters; no package priority |
| `run_signac`, `run_chromap`, `run_macs3`, `run_chromvar`, `run_motifmatchr`, `run_cicero`, `run_cicero_cds`, `run_archr`, `run_monalisa` | Existing package-level native scientific APIs and their distinct input/resource contracts |
| `epizoo_embed_cells`, `adapt_epizoo_species`, `posttrain_epizoo_model` | EpiZoo inference with compact H5AD/NPY/ordered IDs, qualified species adaptation and explicit native model training |
| `inspect_scATAC`, `inspect_raw_scATAC`, `inspect_scATAC_fragments` | Bounded inspection of supplied processed or raw inputs |
| `annotate_scATAC_cell_types`, `transfer_cell_labels`, `evaluate_cell_clustering` | Native annotation, reference-to-query transfer and clustering evaluation |
| `call_scATAC_peaks`, `compute_motif_accessibility` | Existing task-level peak calling and motif accessibility with exact scientific source/resource binding |
| `adopt_scATAC_cell_by_ccre`, `adopt_scATAC_cell_by_features` | Exact external matrix adoption under the existing measurement/reference contracts |
| `validate_scATAC_feature_space`, `build_replicate_pseudobulk`, `run_replicate_differential_accessibility` | Declared feature-space validation, replicate aggregation and differential accessibility |
| `generate_regulatory_sequences`, `predict_regulatory_sequences`, `evaluate_regulatory_predictions`, `optimize_regulatory_sequences`, `prepare_scatac_regulatory_sequences` | Existing native regulatory-sequence capabilities and exact scientific input preparation |
| `invoke_native_function` | Direct structured native calls, independent of AI planning |

Current execution uses the shared Executor, native process owner, NativePublication,
RunStore, SessionTurn and Revision. Evidence, figures and downloads project actual
accepted results; unsupported projections fail closed and arbitrary result fields
never become report facts. Historical milestone references preserve their accepted
results and limitations without re-registering retired execution tools.

M11.1 is complete at the data-domain/artifact layer: immutable reference identity
and library/barcode processing contracts are available through their modules.
They add no registered scientific tools. Reference selection and library/barcode
decisions remain independent. Completed M11.2 FASTQ preprocessing consumes both
alongside a freshly verified M10 intake manifest. M11.3a introduced the
producer-neutral v2 boundary, M11.3b qualified external adoption, and M11.3c
qualified corrected-CB BAM transformation. M11.3d now converges FASTQ, BAM and
external fragment inputs on verified producer-neutral `scatac-fragments.v2`;
transitional fragments v1 is retired from the current runtime. The common
reader is v2-only. FASTQ retains its exact qualified M11.2 science and rich
producer record; its current recovery policy is
`prepare-scatac-fragments-fastq-v2`.

Generic v2 content/resource verification alone does not qualify producer
profiles. FASTQ, BAM and external routes retain their producer-specific
verification and distinct support definitions; upstream history remains
subject to each producer's declared verification limits. Current downstream
consumers use the common v2 interface, not origin-based scientific routing.

This pre-release migration intentionally rejects historical v1 fragment
artifacts and does not support resuming their persisted runs/receipts. There
is no automatic upgrade or permanent dual-runtime compatibility. Git history
preserves the historical implementation; milestone sections below describe
behavior at their original checkpoints, superseded by the current contract.
M11.4a freezes QC science/resources through immutable QC bundles, deterministic
transcript-TSS construction, independent source reinspection, and narrow local
pysam/BEDTools qualification. These data-layer APIs are unchanged by M11.4b.
See [the M11.4a contract](docs/history/m11.4a-qc-resources.md).

M11.4b implements `compute_scATAC_qc` as tool sixteen, publishing immutable
`scatac-barcode-qc.v1` metrics for all observed namespace/barcode tuples. Every
canonical record counts once, independent of producer support. QC-contig records
contribute endpoints at start and end-1, without another shift, to the exact frozen
TSS windows; distinct/opposite-strand TSS multiplicity remains. Exact rational
enrichment and nucleosome signal retain stable null reasons. No barcode is selected
or automatically called a cell. The aggregate length histogram is whole-artifact,
with 1–1000 and >=1001 bins, over QC-contig records only.

Fresh generic v2 and applicable producer-specific verification, exact parent
reference matching, QC-source reinspection, and runtime/resource qualification
are mandatory. Production uses only explicit `AGENT_QC_BEDTOOLS`; the independent
binary-search verifier never invokes the production intersection. Production
QC bundles require an independently provisioned `AGENT_QC_RESOURCE_CATALOG`
attestation binding exact resource/reference/annotation identities and release.
Tiny synthetic execution requires `AGENT_QC_ALLOW_SYNTHETIC=1`; it is not biological
qualification. M11.6b now provisions the exact production hg38/mm10 bundles
and immutable operator catalog; biological qualification remains deferred.

Policy `compute-scatac-qc-v1` binds exact durable execution, source/resource/method
and runtime identities to atomic verified publication. Recovery reconstructs QC
independently without production recomputation. Existing cooperative cancellation
handles private scratch and preserves published success. Figureless evidence and
reports contain bounded verified summaries, never the per-barcode table.
V4 remains default; explicit v3 retains its payload contract with lossless prompt
description sharing and shorter internal schema references. Existing size budgets
are unchanged. V4 also losslessly encodes repeated request-source mode labels
through a prompt legend; the public catalog, compiler and wire payloads are
unchanged. See [the M11.4b contract](docs/history/m11.4b-barcode-qc.md).

M11.4b synthetic acceptance passes all 78 new QC tests within the full lightweight
suite: 3,266 passed, 81 skipped, 7 existing warnings (647.57 seconds). Rehashed
scientific forgeries fail source-level verification; three producer fixtures with
support totals 5/2/1,100 yield byte-identical QC tables/histograms. These results
do not establish biological preprocessing or cell-calling acceptance.

The final M11.4b acceptance audit corrected malformed BEDTools incidence acceptance
and a publication-token/fresh-binding mismatch when qualification catalog bytes
change between reads. Science, artifact schema and policy remain unchanged.
After these fixes, all 88 QC tests and the full lightweight suite pass:
3,276 passed, 81 skipped, 7 existing warnings (660.97 seconds).

M11.4c adds `select_scATAC_cells` as tool seventeen. It consumes exact verified
`scatac-barcode-qc.v1` plus caller-supplied `explicit_qc_thresholds.v1`, producing
immutable `scatac-cell-selection.v1`. At M11.4c, minimum QC-record depth and TSS
enrichment required explicit values. USI-3C now supplies owner starting defaults
of 1000 and 4 for omissions, respectively; validated explicit values (including
zero) and captured same-task values take precedence. Defaults are adjustable,
not universal biological optima or ArchR-equivalent scores. Qualified QC/TSS
resources remain mandatory. Optional minimum flank evidence, maximum QC depth
and maximum nucleosome signal are disabled when absent/null. Inclusive comparisons
use exact integers/rationals. Undefined TSS fails; undefined nucleosome signal
fails only with its maximum enabled. Every observed tuple receives a decision with
all applicable ordered reasons; empty selection succeeds. Statistical calling is
`none` / `not_assessed`; selected barcodes are QC-selected candidate cells.

A selected-only sidecar supplies contiguous future matrix row indices in original
namespace/barcode ASCII tuple order. Reversible canonical unpadded base64url IDs
retain original identities. A dedicated digest includes the formally defined empty
set. Fresh selection verification independently reconstructs thresholds, decisions,
rendered IDs, selected order and summaries over freshly verified QC. Ordinary
selection calculation reads only the QC table. QC qualification and exact lineage
remain bound; synthetic provenance cannot become production-qualified.

Recovery policy `select-scatac-cells-v1` binds exact durable execution, arguments,
QC hash, selection profile and thresholds. Atomic publication, receipt recovery,
cooperative cancellation and bounded figureless reporting use existing orchestration.
V4 remains default; explicit v3 remains structurally supported. Lossless prompt-only
catalog value/key sharing and omitted trailing null guidance preserve complete
semantics without raising size ceilings. Metrics-only QC remains valid, with no
mandatory or automatically inserted selection.

M11.4a, M11.4b and M11.4c complete M11.4 under the narrower explicit-QC-selection
scope. Automatic statistical cell calling, doublets, FRiP, QC peak/cCRE/blacklist
overlap metrics and M11.8 biological validation remain deferred. M11.5c now
registers matrix execution.
M11.4c did not provision production resources; M11.6b now supplies hg38/mm10
QC bundles/catalog without claiming biological cell-calling acceptance.
See [the M11.4c contract and M11.5 handoff](docs/history/m11.4c-explicit-selection.md).
M11.4c final lightweight acceptance passes all 121 selection tests within the full
suite: 3,398 passed, 81 skipped, 7 existing warnings (882.62 seconds). The affected
suite passed 1,514 tests; final planning/catalog checks passed 144. Complete catalog
sizes are v3 22,402 + 15,428 = 37,830 bytes and v4 19,211 + 11,269 = 30,480 bytes,
within unchanged ceilings. These are software/synthetic results, not biological
cell-calling acceptance.

M11.5a freezes `canonical-fragment-record-overlap-counts.v1`, a closed matrix
artifact contract, exact sparse logical identity, deterministic H5AD-vocabulary
reference provisioning and a bounded M11.5-specific BEDTools qualification harness.
It explicitly supersedes M11.1's support-weighted matrix proposal. The full mouse
reference is now project-authorized and derived through the existing reference
interface. M11.5a introduced no matrix-building tool, full construction, independent
matrix reconstruction or Planner/Application integration; the registry then
remained at seventeen. See [M11.5a](docs/history/m11.5a-matrix-contract.md).
Focused M11.5a acceptance passes 93 tests; relevant combined regression passes
748 tests. Full mouse reference provisioning/reinspection reproduces the accepted
BED and portable reference identities. These results qualify contracts/resources
and bounded mechanics, not biological matrix construction or model readiness.

M11.5b implements data-layer `build_cell_by_ccre` and `verify_cell_by_ccre` with
unchanged M11.5a science. Verified fragments, exact selection and full reference
produce a single int64 CSR H5AD plus the frozen manifest. SQLite bounds selected
lookup, record identity, duplicate-incidence rejection and aggregation. Production
uses the pinned BEDTools profile; independent verification reconstructs every
entry through a separate augmented interval tree and disk aggregation. Empty
selection and zero rows/columns remain valid. Human/mouse share both algorithms.
Publication verifies the complete private stage before atomic rename and supports
cooperative cleanup. That data-layer milestone did not introduce registry, Planner,
Application, evidence/reporting or durable receipt/resume integration. Synthetic
acceptance and operational bounds are recorded in
[the M11.5b implementation record](docs/history/m11.5b-matrix-construction.md).

M11.5c registers `build_scATAC_cell_by_ccre` as tool eighteen, reusing the frozen
M11.5a/b science. Raw input → verified fragments → qualified QC → explicit selected
candidates → full ordered cell-by-cCRE matrix now composes through existing semantic
ports and AgentApplication. Three exact manifest path/SHA pairs and managed output
are the public inputs; `AGENT_MATRIX_BEDTOOLS` is operator runtime configuration.
No scientific matrix knobs or species-specific construction branches are added.

Policy `build-scatac-cell-by-ccre-v1` binds exact arguments, durable execution and
matrix profile. An outer receipt envelope preserves the frozen two-file matrix
artifact. Resume never reruns production; existing recovery/verification/evidence
boundaries freshly invoke the independent verifier, including upstream verification
and disk-backed scientific reconstruction. Cooperative cancellation cleans private
work and terminates active intersection; published terminal success is preserved.
Evidence and deterministic figureless reporting describe canonical fragment-record
counts, full axes, zero rows and the overlap diagnostic without model-readiness or
cell-calling claims. Nonempty outputs compose with explicit existing feature-space
validation; empty matrices remain successful but downstream nonempty rules persist.

Complete v3/v4 catalogs retain all semantic content and existing size ceilings via
lossless phrase sharing and shared/pruned schema definitions. Executable wire
payloads, compiler rules, provider routing and science are unchanged. Scripted
provider tests establish interface correctness, not live-provider planning quality.

Full-mm10 production-chain execution remains operational acceptance work.
M11.6b now supplies the operator-qualified mm10 QC reference and catalog dependency.
The accepted full 1,341,077-column mouse component result is unchanged; QC lineage
is not relaxed. Automatic statistical calling, doublets, FRiP filtering, peak calling,
raw-derived EpiZoo preprocessing/inference and biological throughput qualification
remain deferred. See [M11.5c API, lifecycle and acceptance](docs/history/m11.5c-agent-integration.md).

M11.5c final acceptance passes 45 focused integration tests, 1,071 orchestration/
Application/report regressions, and 979 relevant data/integration tests with 28
skipped. The complete lightweight suite passes 3,563 tests, with 83 skipped and 7
existing warnings (1,323.45 seconds), all `RUN_*` gates disabled. Complete catalog
sizes are v3 22,315 + 15,480 = 37,795 bytes and v4 18,977 + 11,460 = 30,437 bytes,
within unchanged ceilings. These are software/synthetic acceptance results.

The exact current fragment boundary is documented in
[the M11.3d contract](docs/history/m11.3d-fragment-convergence.md).
Detailed contracts follow.

**Milestone 11.6 — Production Reference & Runtime Resource Provisioning is complete.**
Its accepted components are:

- [M11.6a — Production resource specification and operator workflow](docs/history/m11.6a-production-resource-specification.md): source-authority and complete contig-review gates, immutable catalog retention, and separate build/publication locations.
- [M11.6b — Production parent/QC resources and qualification](docs/history/m11.6b-production-qc-resources.md): authenticated human/hg38 and mouse/mm10 parents; full ordered cCRE vocabularies of 1,355,445 and 1,341,077; production-qualified GENCODE 49 and M25 QC resources, independent reconstruction, and the immutable two-species qualification catalog.
- [M11.6c — Full-reference Chromap resources and runtime handoff](docs/history/m11.6c-production-chromap-resources.md): durable qualified patched Chromap, full hg38/mm10 indexes, exact pre/post-publication verification, unique lookup, negative gates and bounded non-biological usability checks.

Qualified QC BEDTools and matrix BEDTools retain their separate profiles. The
complete production handoff uses only `AGENT_QC_RESOURCE_CATALOG`,
`AGENT_QC_BEDTOOLS`, `AGENT_MATRIX_BEDTOOLS`, `AGENT_CHROMAP_BIN`, and
`AGENT_CHROMAP_INDEX_ROOT`; machine-local activation remains explicit and outside
portable scientific contracts. Production resources and indexes remain outside Git.

M11.6b's accepted hardening raises only the qualified GTF annotation-source
engineering bound to 4 GiB. Parent resources, TSS, lineage, synthetic annotations
and other QC sidecars retain 2 GiB. Parser/transcript/TSS semantics and all other
scientific limits are unchanged. Focused tests passed 126; the affected QC suite
passed 208; full lightweight acceptance passed 3,579 tests, with 83 skipped and
7 existing warnings in 1,409.40 seconds (exit 0), all RUN_* gates disabled and no
exclusions. M11.6c changed no runtime/source code; 198 contract/orchestration and
5 guarded synthetic backend/runtime tests passed.

Both full indexes were constructed successfully on the current lab host. Native
sizes are 12,552,803,536 bytes (human, ≈12.55 GB) and 11,780,233,560 bytes (mouse,
≈11.78 GB). Human child RSS was observed at approximately 26.1 GiB. The mouse
RSS observation was not isolated and is not an independent mouse peak. These
operator observations define neither universal hardware minima nor throughput
qualification.

M11.6 establishes production resource readiness and runtime qualification only.
It does not establish real biological raw-data acceptance, biological preprocessing
correctness, production throughput qualification, automatic statistical cell
calling, doublet detection, FRiP, peak calling or biological model-readiness.
Selection retains `cell_call_method=none`, `cell_call_state=not_assessed`, and
`selection_method=explicit_qc_thresholds.v1`. ToolRegistry remains 18. Planner,
semantic compiler, v3/v4 wire schemas, Application, fragment science, M11.4
QC/selection science and M11.5 matrix science are unchanged. No provisioning
capability becomes a Planner-visible scientific tool.

**M11 RAW PREPROCESSING ACCEPTED AND CLOSED.**
[M11.8 — Biological Validation & Raw Preprocessing Closeout](docs/history/m11.8-biological-closeout.md)
completes representative biological/production acceptance of the preserved human
PBMC Next GEM FASTQ run `m117b-pbmc1k-nextgem-r1:run`, building on M11.7 execution
and Post-M11.7b scientific/application acceptance. The original explicit thresholds
remain unchanged. Bounded inspection reused four schema-2 authorities with zero
scientific execution or owner reconstruction, and left preserved artifacts,
terminal state, evidence and reports unchanged. No production/source/test changes
or new authority layer were needed; no regression was repeated for documentation.

The 1,119 QC-selected candidates contain 82.2282% of canonical fragment records;
median QC depth is 14,358, Agent TSS enrichment 29.376 and nucleosome signal 0.579.
The full 1,119 × 1,355,445 int64 CSR has 11,535,823 nonzeros and no empty rows.
Retained high-depth/nucleosome outliers are explicitly documented, not filtered
post hoc. Statistical cell calling remains `none/not_assessed`; singlet purity,
cell-type composition, model readiness, universal throughput and real BAM/external/
mouse biological generalization are not established. Historical route-specific
biological deferrals below remain coverage limits, not silently satisfied tests.

**M12 MATRIX-LEVEL INPUT SUPPORT CLOSED.**
The [final M12 closeout](docs/history/m12-matrix-level-input-closeout.md) supersedes the
open-status and proposal language in the preserved [initial audit](docs/history/m12-matrix-level-input-audit.md)
and M12.1 milestone record. M11.8 retains its original designation.

**M12.1 EXACT EXTERNAL CELL-BY-CCRE ADOPTION ACCEPTED.**
M12.1 implements the narrow external variant `scatac-cell-by-ccre.external.v1`
through `adopt_scATAC_cell_by_ccre`. It requires exact complete reference columns,
unique ordered source cells, canonical signed-int64 CSR and explicit external
`fragment_counts`, `insertion_counts` or `binary_accessibility` declarations.
The existing matrix owner independently proves source/output conservation;
no fragment/QC/selection history or model readiness is fabricated. Matrix v1
science/serialization remains unchanged. Shared publication, schema-2 authority,
PLAN_ONLY and figureless Application reporting retain their existing boundaries.
See [M12.1's exact input and acceptance contract](docs/history/m12.1-exact-external-cell-by-ccre-adoption.md).
M12.1 is the supported production matrix-level input path. Raw FASTQ/BAM/fragments
→ canonical cell-by-cCRE remains supported through the existing explicit stages.

**M12.2 GENERIC ORDINARY CELL-BY-PEAK PROJECTION IS UNSUPPORTED BY DESIGN.**
EpiZoo uses count-dependent TF-IDF ranking and rank embeddings; aggregated peak
counts cannot generally recover localized canonical fragment-derived counts.
M12.2a's 32-cell paired PBMC validation separated canonical count/rank loss (C→B)
from additional peak-geometry distortion (B→P). Material support changes, shifts
beyond canonical sampling variability and severe paired-cell failures did not
justify production approval, despite high median cosine similarity. This does
not prove every possible peak vocabulary must fail. The decision is scientific
and product scope, not unfinished implementation. No projected artifact profile
or fallback conversion is approved: do not silently use largest overlap,
fractional weighting, count copying or binary OR. Exact adoption, matrix-owner
authority, scientific contracts and the nineteen-tool registry remain unchanged.
Durable evidence and the bounded findings are linked from the M12 closeout.

## Historical Milestone 13 primary annotation contract

This section records the original M13 contract and acceptance. Current direct
peak admission is extended by R3; R6 above replaces ordinary native replay with
versioned completion checks and adds accepted Leiden grouping handoff. The
canonical-only restrictions and replay counts below describe historical M13,
not current requirements for direct annotation.

[M13.5](docs/history/m13.5-agent-annotation-integration.md) exposes
`annotate_scATAC_cell_types`. Canonical `scatac-cell-by-ccre.v1` with the accepted
`canonical-fragment-record-overlap-counts.v1` profile is its initial supported
matrix input. It requires an already accepted matrix run/step with schema-2
scientific authority, an exact independently supplied ordered cell/group TSV,
and pinned gene/signature resources with explicit species, assembly and
biological tissue/context. A bounded `scatac-annotation-inputs.v1` specification
binds those prerequisites. The trusted source RunStore and pinned MAESTRO/R
runtime are operator configuration, never planner-selected execution resources.
M12 external adoption, insertion counts, arbitrary binary/count matrices and
ordinary peaks are not qualified annotation inputs.

The accepted M13.3/M13.4b component owns its private sparse binary working copy,
MAESTRO Enhanced RP, native marker statistics, signature scoring and primary
assignment. A unique positive usable maximum assigns the primary annotation;
insufficient evidence, nonpositive maxima and positive ties retain missing labels
with explicit statuses. Sparse unique positive evidence remains assigned. There
are no new thresholds, hidden tissue defaults or PBMC-specific engine branches.
Another tissue is represented through explicit appropriate resources/context.
Annotation consumes groups and never performs or implicitly schedules clustering.

Publication produces `scatac-cell-type-annotation.v1` and a new annotated H5AD.
The canonical source remains immutable. Every cell, full ordered cCRE vocabulary,
canonical sparse value and existing matrix metadata is preserved. Compact obs
columns are `annotation_group`, `primary_annotation`, and `annotation_status`;
missing labels are real categorical missing values. Large RP/marker/candidate
and coverage evidence remains in sidecars. Matrix science belongs to the source
matrix authority; M13 owns annotation, exact propagation and derivative
preservation. The annotated dataset composes through the existing canonical
matrix-H5AD semantic port while its annotation authority stays separate.

The existing accepted-authority loader validates source execution, publication,
lineage and current artifact/resource integrity without reconstructing upstream
M11/M12 science. M13 independently reloads inputs and replays the pinned primary
backend once, checking its own evidence, assignments, propagation and derivative.
This is scientific backend replay, not a second implementation of RP/statistics.
Existing schema-2 authority, staged/fsynced atomic publication, receipts and
cooperative cancellation are reused. Active R children are reaped on cancellation.
Application evidence/reporting and terminal resume reuse accepted M13 authority.
Strict annotation verification and interrupted-publication recovery verify M13
only; recovered annotation authority survives subsequent revalidation. Historical
raw-only recovery contracts remain unchanged. PLAN_ONLY performs no scientific IO.

Validation is optional and non-gating. Option A keeps CellMarker corroboration
and EpiAgent supervised validation private. Neither overwrites primary annotation
or rescues unresolved cells; no voting or combined confidence exists. Each model
owns its preprocessing. EpiAgent retains its qualified exact-float32 working-copy
boundary and pinned checkpoint, outside canonical matrix ownership. Historical
PBMC 899/904 broad-lineage concordance is not accuracy, and EpiAgent-NT has no
explicit NK class. No validator is invoked by the public primary tool.

Automatic clustering, tissue inference, LLM biological guessing, arbitrary peaks,
unqualified matrix semantics, cross-species/ontology mapping, classifier training,
public validator exposure, automatic label correction and guaranteed fine-subtype
accuracy remain deferred or unsupported. PBMC is a qualification example, not
the supported-tissue boundary; other tissue/mouse biological qualification is
not implied. The single preserved PBMC public-path acceptance reproduced all
1,119 cells, 1,090 assigned and 29 unresolved, with exact accepted group/per-cell
labels, unchanged canonical matrix bytes/content and unchanged source authority.
Production plus one M13 owner replay completed in 348.20 seconds; Application
presentation and terminal resume reused authority. Upstream owner reconstruction
and validator execution counts were zero. M13-focused tests passed 72; the related
owner/publication regression passed 151. The one permitted full lightweight run
reported 3,861 passed, 83 skipped, three catalog-related failures and seven
existing warnings. All three failures were corrected; the final affected
planning/orchestration regression passed 896 tests, and the report-label correction
passed 85 reporting/Application tests. No second full run was performed. A clean
full-suite pass on the corrected final revision remains the bounded closeout
follow-up; Milestone 13 is not yet unconditionally closed. Exact records and the
unchanged catalog ceilings are documented in the linked integration record.

## Milestone 14.1 — Neutral regulatory-feature reference and external adoption

[M14.1](docs/history/m14.1-regulatory-feature-adoption.md) adds data-layer
`regulatory-feature-reference.v1` and `scatac-cell-by-features.external.v1`.
Explicit scientific-name/NCBI-taxonomy identity, assembly, verified FASTA/FAI,
ordered coordinate vocabulary and declared feature category remain distinct
from curated-cCRE or model-readiness claims. Exact external adoption reuses the
existing matrix owner, sparse conservation verifier and publication lifecycle.
Legacy human/mouse schemas and science are unchanged. No ToolRegistry entry,
Planner/Application integration, raw-species generalization or EpiZoo execution
is added. Schema-2 issuance requires an existing owner proof; parsed records
alone confer no authority. Cross-run admission awaits registered integration.
Acceptance: 63 dedicated tests; combined compatibility regression 555 passed,
2 skipped; final full lightweight suite 4,008 passed, 83 skipped, 7 existing
warnings (1,312.48 seconds), all `RUN_*` gates disabled.
See the linked record for APIs, validation and deferred scientific questions.

## Milestone 14.2 — EpiZoo species-adaptation backend qualification

[M14.2](docs/history/m14.2-epizoo-species-adaptation.md) adds the data-layer
`adapt_epizoo_species` adapter and `epizoo-target-model.v1`. The initial profile
accepts M14.1 exact neutral `fragment_counts` only. Public EpiZoo owns target-corpus
DF/TF-IDF, sentences, SEAM, transfer and SR/CCA post-training. Compatible datasets
form one explicitly ordered sparse training corpus. Human/mouse embedding science
is unchanged. The real supplied EpiZoo/SEAM bundles, exact retained source rows,
local custom code, strategy, profile and runtime are bound without Planner exposure.

Final technical acceptance uses four artificial cells and all 32 artificial
features, the unchanged 30-layer model and ten public trainer attempts: seven
optimizer steps applied and three were skipped by public AMP. Strict reload,
finite forward, atomic publication, schema-2 authority and operation-local reuse
passed; peak allocated GPU memory was 4.756 GiB on the RTX 4090. This is neither
biological adaptation nor full-vocabulary capacity acceptance. Mapped transfer
has deterministic fixture/tool coverage; real mapped/macaque resources remain
incomplete. Only completed publications recover; exact interrupted-training
resume, cross-run registered authority admission, public inference routing and
Registry/Planner/Application integration remain deferred. The registry stays at
twenty. See the linked record for precise scientific/resource contracts and tests.

Final acceptance: 21 focused EpiZoo tests and 62 dedicated Agent tests passed.
The full lightweight Agent suite passed 4,070 tests, with 83 skipped and seven
existing warnings in 1,360.65 seconds, all `RUN_*` gates unset. Fresh-process
completed-publication recovery passed with zero training and SEAM-production
calls. No real mapped-species or biological performance acceptance is implied.

Provenance closeout freezes EpiZoo at
`029cd631d0f9806a646c4a3b42ce10b958f2b67f`. The final
`qualification-final` acceptance regenerated resource bundles and repeated
the unchanged real bounded path against that revision; 21 EpiZoo and 62 Agent
focused tests passed again. EpiZoo/resource hashes and scientific settings remain
unchanged; one Agent initializer EOF blank line was removed, with fresh artifacts
generated against its final code hash. The public 500,000-attempt production candidate is not redefined;
biological attempted-versus-applied schedule qualification remains deferred.

## Milestone 14.3 — Public species-adaptation integration

[M14.3](docs/history/m14.3-species-adaptation-integration.md) exposes
`adopt_scATAC_cell_by_features` and `adapt_epizoo_species`; registry count is 22.
The new capability is metadata only. Neutral matrix ports remain distinct from
legacy canonical matrix/H5AD routes. The public adaptation specification binds
exact target reference/species/assembly, real source/SEAM bundles, explicit mapping
when requested, and a named qualification or production-candidate profile.
M14.1/M14.2 science and committed EpiZoo remain unchanged. No fallback, model-readiness
inference, target-model inference routing or arbitrary-species raw processing exists.

Application reuses existing schema-2 authority, receipts, cancellation and recovery.
Matrix conservation and adaptation structural proofs are reused for figureless
verified evidence/reporting without repeated production. PLAN_ONLY performs no
scientific IO. Interrupted training is not exact-resumable. Public integration
currently accepts one target matrix; backend joint-corpus support remains intact.
The linked record explicitly documents catalog growth and adjusted full-catalog
regression-test ceilings; scoped planning algorithms and guidance are unchanged.

Bounded public-path technical acceptance used the complete four-cell/32-feature
M14.2 fixture and real qualified weights: ten trainer attempts, seven applied
updates and three AMP skips. Matrix owner, SEAM, training and adaptation owner
each ran once; fresh-process recovery repeated none. This is not biological
performance acceptance. Final full lightweight regression passed 4,093 tests,
with 83 skipped and seven existing warnings (1,391.66 seconds), all RUN_* gates
unset. M14.3 is ready for review; commit/push await user closeout review.

## Milestone 14.4 — Real macaque mapped-reference technical acceptance

[M14.4](docs/history/m14.4-real-macaque-mapped-acceptance.md) passes the public mapped
path on all 331 supplied Macaca fascicularis cells and all 615,873 macFas5
features. Explicit operator-declared `fragment_counts` and exhaustive external
BED/H5AD representation preparation preserve the original data and feature order;
historical fragment production is not independently reconstructed. The exact
supplied chain maps 339,396 targets to 320,317 retained human checkpoint rows;
276,477 targets remain unmapped. Real target SEAM, mapped/shared inheritance and
unchanged native unmapped initialization passed before training.

The unchanged batch-1 qualification profile completed ten attempts and ten applied
updates with zero AMP skips. Peak allocated/reserved GPU memory was 18.210/20.693
GiB. Strict reload, finite full-decoder forward, atomic publication and figureless
Application reporting passed. Matrix/adaptation owners each proved their scope
once; fresh-process recovery repeated no scientific execution, and chain-copy
mutation rejected reuse. Agent focused tests passed 148; EpiZoo qualification
tests passed 21. No production code changed and no full suite was rerun. Registry
remains 22. This is bounded technical acceptance, not biological performance,
convergence, production-scale sufficiency or public target-model inference.
Closeout awaits user review; resources/checkpoints remain outside Git.

## Milestone 14.5 — Binary de-novo species-adaptation qualification

[M14.5](docs/history/m14.5-real-zebrafish-de-novo-acceptance.md) adds the distinct
`epizoo-species-posttraining-binary-de-novo.v1` profile. Public execution requires
explicit `binary-de-novo-qualification.v1`, an exact neutral `binary_accessibility`
matrix and `de_novo` with null mapping. Binary mapped-reference/production and
all insertion-count adaptation remain unsupported. Original fragment-count
profiles and their scientific hash remain unchanged; binary/count equivalence
is not claimed. Matrix conservation, EpiZoo preprocessing and training science,
model architecture, Planner algorithms, catalog ceilings and 22-tool membership
are unchanged. Publication, receipt and authority bind the selected profile.

The operator-approved real Danio rerio/danRer11 corpus preserves all 2,000 cells,
466,307 ordered features and 2,970,369 binary nonzeros. Full supplied FASTA/FAI
validation passed without regenerating the index. Exact int64 CSR preparation
preserves all values and axes, without fragment/QC/selection lineage. Same real
EpiZoo/SEAM weights and unchanged EpiZoo revision are newly qualified against the
updated Agent adapter hashes. The real target SEAM and de-novo initialization
passed; ten trainer attempts applied ten updates with zero AMP skips and finite
losses. Strict reload, finite full-decoder forward, atomic publication and
figureless reporting passed. Fresh-process recovery repeated no science; DF
artifact mutation rejected reuse and exact restoration recovered success. Focused
Agent tests passed 180, catalog/benchmark checks 118, and EpiZoo qualification
tests 21. The single full lightweight run passed 4,125 tests with 83 skipped and
seven existing warnings (966.07 seconds), exit 0; all RUN_* gates unset. This is bounded technical qualification, not biological
convergence/performance or production-scale sufficiency. Commit/push await review.

## Milestone 14.6 — External fragments to neutral regulatory-feature matrices

[M14.6](docs/history/m14.6-fragment-feature-matrix.md) adds the data-layer
`neutral_fragment_import.import_external_fragments`, `scatac-explicit-cells.v1`,
and `fragment_feature_matrix.build_cell_by_features`. Output contract
`scatac-cell-by-features.v1` proves canonical fragment-record overlap counts,
distinct from M14.1 external matrix conservation. The new neutral counting
profile preserves M11 counting algorithms while explicitly naming features and
caller-ordered cells rather than cCREs and QC selection.

External adoption retains the exact 10x source profile and `scatac-fragments.v2`,
with a closed neutral reference-binding variant. Registered human/mouse import,
FASTQ/BAM, QC/selection, cell-by-cCRE, EpiZoo and Planner scopes are unchanged.
The shared BEDTools production engine and independent interval-tree matrix owner
preserve unit-per-record counting, complete ordered axes and canonical int64 CSR.
Absent requested barcodes fail; present zero-overlap cells and zero columns remain.
Reference compatibility requires exact species/assembly and genome/contig identity.

Existing atomic publication, receipts and schema-2 owner proofs are reused.
Compatible operation-local verification/recovery avoids owner reconstruction;
standalone recovery remains deep. M14.6 matrix reuse additionally binds current
external source/index integrity without changing existing historical-source
policies. Public RunStore admission/integration and biological acceptance remain
deferred. Registry stays at 22; no arbitrary-species QC, FASTQ/BAM or calling is
introduced. Validation and bounded synthetic acceptance are recorded in the linked
milestone document. M14.6 is scientifically and architecturally accepted; the
unchanged bounded acceptance passed again under
`/home/likeyi/program/agent-acceptance/m14.6/bounded-final/`, completing durable
provenance closeout. Commit/push are authorized; the next milestone has not begun.

M14.6 focused acceptance passes 74 tests; relevant M11/M14.1 compatibility passes
801 tests with 3 guarded skips. The broader run passes 4,174 tests with 83 skips
and 7 warnings, but is not green: one failure and nine setup errors all arise
from unchanged EpiZoo imports requiring an unavailable CUDA device. Its one
CUDA-dependent preprocessing module was excluded after an initial collection
failure. No M14.6 test failed and no EpiZoo code/environment was changed. Exact
results, the preserved synthetic fixture and the full-suite limitation are in
the linked M14.6 record.

## Milestone 14.7 — Public neutral fragment-derived matrix integration

[M14.7](docs/history/m14.7-public-fragment-feature-matrix.md) registers
`build_scATAC_cell_by_features`; the registry now contains 23 tools. It consumes
pre-provisioned neutral external fragments, `scatac-explicit-cells.v1` and an exact
`regulatory-feature-reference.v1` through grouped request bindings. Existing
M14.6 counting, axes, publication and independent reconstruction remain unchanged.
No explicit-cell provisioning or neutral raw-import tool is added.

The `species_adaptation` capability includes matrix build, external adoption and
adaptation as independent choices. Output `matrix: scatac_cell_by_features.v1`
composes with adaptation through a closed lineage-aware binding; external
`scatac_cell_by_features.external.v1` remains distinct. Legacy human/mouse ports,
QC/calling and model science are unchanged. PLAN_ONLY remains scientific-IO-free;
manifest content compatibility is verified at execution. Zero-overlap rows remain
valid matrix rows but fail unchanged adaptation training eligibility.

Existing Application execution, schema-2 authority, evidence/reporting and recovery
are reused. The durable tiny public acceptance preserves B/A/Z and the M14.6
matrix, with each owner proving once and fresh-process recovery executing zero
science. Figureless reporting makes no QC/cell-validity or model-readiness claim.
Exact acceptance, catalog measurements, validation and limits are in the linked
record. Focused public integration passes 35 tests. Relevant regression reports
1,696 passed and one stale benchmark inventory failure; the corrected benchmark
module passes 30 tests. The initial full run reported 4,233 passed, 83 skipped,
one collected stale inventory failure and seven warnings. The subsequently
user-authorized full regression on the exact corrected tree passed **4,234 tests,
83 skipped, 7 existing warnings in 1,511.09 seconds**, exit 0. All RUN_* gates
were disabled, with no exclusions, CUDA failures or further source/test changes.
The clean run resolves the final validation item. M14.7 is accepted and authorized
for commit/push; the next milestone has not begun.

## Milestone 14.8 — Real macaque primary-nuclear fragment matrix

[M14.8](docs/history/m14.8-real-macaque-fragment-matrix.md) passes real fragment-to-matrix
acceptance using the shared explicit primary-nuclear scope above. Assembly metadata
qualifies macFas5 chr1–chr20 and chrX (female assembly; no assembled Y). All 615,873
M14.4 AllcCRE features remain unchanged. Exact filtering retains 18,107,459 records
and excludes 2,529,160 chrMT records, without aliasing or retained-record changes.
The original fragments and historical incompatible index remain immutable; the
prepared source has a newly qualified BED TBI and normal v2 fragment publication.

All 331 original cells remain present, with 1,565,102 retained records. Public
Application execution independently verifies the complete 331 × 615,873 int64 CSR:
747,060 nonzeros and total 912,907, exactly equal to every M14.4 external matrix
value after proving the exact declared barcode/feature axes. Historical external
authority is not upgraded. Production and each owner ran once; fresh-process
recovery repeats zero science. Classification-review mutation rejects reuse and
exact restoration restores success. Application runtime was 456.93 seconds.

The new scoped snapshot-union ordering bug exposed by real resource paths was
fixed with a focused reproducer; counting and legacy contracts did not change.
Domain regression: 972 passed, 2 skipped before that correction. Final directly
affected regression: 372 passed, including all 12 policy tests. The user-authorized
final full lightweight suite on the exact final tree passed **4,246 tests,
83 skipped, 7 existing warnings in 1,505.18 seconds**, exit 0, with all RUN_* gates
unset and no exclusions. All 332 frozen Python files remained unchanged. The real
acceptance was not repeated; no EpiZoo training or live-provider benchmark ran.
Registry remains 23; scientific/architectural acceptance and final review are
complete, with commit/push authorized. EpiZoo remains clean at its pinned commit;
pre-existing `evals/` is untouched and excluded. No next milestone has begun.

## Current scientific runtime and verification contracts

### Post-M11.7b.1 verification authority foundation

The [verification authority contract](docs/history/post-m11.7b.1-verification-authority.md)
adds versioned scientific, integrity/lineage and presentation scopes. Canonical
v2 integrity and producer-specific FASTQ/BAM/external qualifications are distinct;
none substitutes for another. New durable FASTQ steps persist artifact-bound
authority in accepted step verification. An explicit QC verifier call can reuse
compatible stored authority while retaining integrity/resource checks and QC
reconstruction. Standalone/default calls and recovery remain deep; Evidence,
Visualization and Report integration are deferred. Physical hashing remains;
70→2 optimization is not complete. Legacy M11.7b-2 records are not upgraded.

### Post-M11.7b.2 scientific authority propagation

[Scientific authority propagation](docs/history/post-m11.7b.2-scientific-authority-propagation.md)
extends the .1 foundation to new durable FASTQ, BAM and external fragment steps,
QC, Selection and Matrix. Each layer independently verifies its own science once;
compatible immediate dependency authority replaces covered upstream reconstruction.
Producer qualification scopes remain distinct from generic canonical v2 integrity.
Authority schema 2 explicitly separates historical verified raw-source identities
from current artifact/resource integrity. Ordinary downstream reuse does not scan
or hash raw sources; explicit `current_source_freshness.v1` checks recorded current
source bytes. Operation-scoped reuse validates content, execution, dependency,
resource and verifier identities, and fails closed on mutation or incompatibility.
Standalone and recovery verification remain deep; v1/legacy records are not upgraded.
Later Evidence, Visualization, Report and preserved real-run integration are
recorded in the .3a–.3c sections below.

### Post-M11.7b.3a application authority reuse

Post-M11.7b.3a extends the .2 loader to successful application postprocessing.
Evidence, visualization and report consumers retain fresh application/presentation
checks while reusing compatible persisted scientific authority. Standalone/default
report APIs and runtime recovery remain deep; missing authority takes the existing
strict path without persistent upgrade. Evidence scientific bases describe the
independent proof without claiming it was reconstructed during every consumption.
Old evidence projections are not silently migrated. See the
[application audit and reuse contract](docs/history/post-m11.7b.3a-application-authority-reuse.md).
Legacy qualification and preserved real-run closeout are recorded in .3b/.3c below.

### Post-M11.7b.3b explicit legacy authority qualification

Post-M11.7b.3b adds explicit `qualify_legacy_authorities(store, run_id)` for
successful schema-3 raw-processing runs with supported existing artifact/receipt
contracts but missing current authority (including supported FASTQ authority-v1).
The existing owner verifiers deeply verify outputs; one atomic qualification
sidecar carries current schema-2 authority bound to unchanged terminal history.
Normal loaders remain read-only. No production, historical record rewriting or
artifact/run-state schema migration occurs. Missing evidence and incompatible
authority fail closed. Initial producer qualification requires the source evidence
required by the existing verifier; subsequent reuse retains historical-source
semantics. See the [legacy qualification contract](docs/history/post-m11.7b.3b-legacy-authority-qualification.md).
Actual preserved-run qualification and application closeout are recorded below.

### Post-M11.7b.3c preserved real-run qualification and closeout

The preserved human PBMC 1k Next GEM run `m117b-pbmc1k-nextgem-r1:run`
was explicitly qualified through the accepted .3b API. All four scientific owners
received schema-2 authority; FASTQ retained its distinct producer qualification.
All existing payloads, receipts and terminal execution records remained byte-identical
(`SUCCEEDED`, revision 14). With explicit operator authorization, the incompatible
historical evidence was archived byte-for-byte and the existing application rebuilt
presentation. Rebuild and repeat terminal resume both succeeded without scientific
owner reconstruction or production execution; presentation checks remained active.
No source/test, Planner/compiler, registry, scientific or recovery contract changed.
Standalone and recovery remain strict. See the [real-run closeout record](docs/history/post-m11.7b.3c-preserved-real-run-closeout.md)
for exact identities, counters, invariance and final regression acceptance.
Domain acceptance passed 1,468 tests (3 skipped, 3 existing warnings). Exactly one
full lightweight regression after freeze passed 3,752 tests (83 skipped, 7 existing
warnings); all 275 source/test hashes were unchanged and all RUN_* gates disabled.

### EpiZoo input, inference, and artifacts

The registered `epizoo_embed_cells` tool supports human and mouse only. Its
input H5AD must have the EpiZoo raw feature dimension: 1,355,445 for human or
1,341,077 for mouse. At the configured filter indices, `.var_names` must
exactly match the ordered retained cCRE names in the species resource
(700,460 human or 814,020 mouse retained features). The tool does not project,
convert, align, or reorder arbitrary peak matrices into this feature space.

The tool loads sparse `X` into memory without densification; the backend does
not accept backed AnnData directly. Values must be real, finite, nonnegative,
and integer-like within absolute tolerance `1e-6`. Cells must have unique,
nonempty IDs and positive counts, with retained cCREs remaining after filtering.
The text sidecar cannot represent IDs containing newlines or carriage returns.

The installed EpiZoo backend and local species resources are required:
`cCRE_frequencies_<species>.npy` and `cCRE_filter_idx_<species>.csv`, currently
under `/home/likeyi/program/EpiZoo/data`. Resource dimensions, indices, and
retained names are validated. The lower-level backend accepts `resources_dir`;
the registered tool does not expose that parameter. Its checkpoint default is
`/home/likeyi/program/model_checkpoints/EpiZoo/pretrained_EpiZoo.pth`, with an
explicit `checkpoint_path` override supported. Loading requires an existing
checkpoint compatible with the fixed model architecture and strict state-dict
validation; only the defined deterministic loss buffers may be synthesized.
The loader computes the checkpoint SHA-256, and backend metadata includes
checkpoint and resource hashes.

The registered tool defaults to `device="cuda:0"`, loads float32 model weights,
and fixes `batch_size=4`, `max_length=8192`, `random_sample=True`,
`random_seed=0`, `use_amp=True`, `num_workers=0`, and `show_progress=False`.
AMP is enabled for CUDA. Species, checkpoint, device, and overwrite are tool
inputs; batch size, dtype, truncation, seed, and resource directory are not
registered planning parameters. Unavailable requested CUDA fails without an
automatic CPU fallback. Historical RTX 4090 acceptance is not a guarantee of
full inference support or identical resource use on every selectable device.

The process-local model cache is keyed by resolved checkpoint path, normalized
device, and dtype. A lock serializes cache misses; only successful loads are
cached. Cache identity does not include checkpoint contents or modification
time, so replacing a file at the same path does not invalidate an existing
entry. Cache clearing drops cached references without forcing CUDA allocator
cleanup.

Outputs are `<input-stem>.epizoo_embeddings.npy` with finite float32 shape
`(n_cells, 512)` and `<input-stem>.epizoo_obs_names.txt` in exact input cell
order. The tool checks these values before writing and defaults to
`overwrite=False`. Its lightweight result, persisted for durable runs, records
source/artifact paths, dimensions/dtype, finite/order flags, backend, species,
checkpoint path, and device. It does not persist the backend's full metadata,
including checkpoint/resource hashes and the fixed inference settings, or
content hashes of the two output files. Those fixed settings remain defined
by the implementation; provenance must not be described as richer than the
actual persisted result.

### Verification coverage by tool and artifact

Fresh verification applies each tool's defined checks; it is not universal
content-integrity checking. Standalone EpiZoo orchestration verification checks
result metadata, applicable inspection-dependency consistency, and artifact
existence/non-emptiness. It does not reload or hash `.npy` or ordered-ID
contents. The tool's checks before writing do not imply later content checking
on resume or evidence construction; evidence explicitly records the
`existence_and_nonempty` protection mode for these artifacts.

Transfer adds embedding/ID/reference-label content digests and annotation-file
integrity checks, but does not rerun kNN or fully hash checkpoint contents.
Clustering evaluation and annotation evaluation recompute their defined metrics.
Pseudobulk verification independently recomputes exact SUMs. DA independently
reconstructs preparation and reruns the frozen statistical contract through its
separate SHA-pinned R verifier. Reporting calls no registered scientific tool,
but fresh evidence verification can still perform these computations. Detailed
artifact-specific guarantees remain in the M6–M8 contracts below.

### Differential-accessibility runtime configuration

DA execution and independent DA verification require `AGENT_EDGER_RSCRIPT` in
the process environment. Its value must be an absolute path resolving to an
existing executable file named `Rscript`. The intended runtime is the isolated
`agent-edger` environment with the exact R/Bioconductor/edgeR and supporting
package versions listed in M8.2; an executable path alone does not satisfy the
package-compatibility checks. Missing or invalid executable-path configuration
fails with `RSCRIPT_UNAVAILABLE`. There is no automatic Conda-environment or
PATH discovery.
This is runtime/environment configuration, never an `AgentRequest` scientific
parameter or a planner-selected executable. Repository-controlled production
and verification scripts retain their existing execution boundaries.

## Current Planner contract

### Responsibility and registry authority

**LLM owns choices; Agent owns facts and deterministic consequences of choices.**
The LLM/user owns natural-language intent, tool selection, workflow/DAG
composition, genuinely ambiguous producer/source or source-port selection,
reference/query/ground-truth roles, scientific choices, and ambiguous optional
parameter scope. Scientifically valid noncanonical DAGs remain admissible.

Agent owns registered interface facts, allowlisting, legal semantic ports,
reviewed unique request-source binding, grouped semantic-port/channel expansion,
exact argument/result mappings, `StepOutputRef` construction, induced
dependencies, defaults, canonicalization, strict `AgentPlan` construction,
validation, diagnostics, and whole-plan preflight. Lowering constructs the
existing `AgentPlan`, `PlanStep`, and `StepOutputRef` types and canonicalizes
mechanically redundant graph representation. The semantic compiler
**deterministically lowers semantic choices into executable plan contracts**.
It is not merely a formatting layer.

> Unique, explicitly authorized deterministic mappings may be derived by Agent
> code; zero or multiple legitimate semantic choices must not be silently guessed.

A missing optional choice may preserve a reviewed tool default. Explicit `False`
and legal explicit `None` remain distinct from omission. Generic optional
selectors with multiple destinations require explicit scope. An explicitly
scoped structured selector may be compiler-bound without redundant LLM output
only when it has one reviewed destination and no competing source. Reviewed
embedding, transfer, and downstream parameters use this generic rule.

`ToolSpec.planning` and argument/result planning guidance describe roles,
artifact flow, source eligibility, provenance, parameter preservation, and
bindability. They do not independently authorize compiler behavior or create a
runtime semantic oracle. Reviewed `ToolSpec.semantic_planning` is authoritative:
consumer/producer ports, logical members, grouped request sources, exact
argument/result mappings, upstream permissions, and lineage constraints.
Catalog, schema projection, and compiler derive from that single authority;
there is no central tool-name-specific mapping catalog.

A normal future tool should ordinarily require implementation, execution/result
contracts, `ToolSpec` registration, reviewed semantic metadata, focused tests,
and benchmarks—not provider-specific rendering, workflow templates, or changes
to the generic compiler, executor, runtime, persistence, or recovery. Missing
reviewed metadata for required scientific/request parameters fails closed;
never infer, ignore, or silently default such parameters. Production must not
import the benchmark-only semantic oracle. Keyword/regex routing, workflow
classifiers/tables, string-similarity guesses and reference/query positional guesses
are prohibited in LLM planning, semantic lowering, recovery and workflow inference.
AI Research uses LLM planning with deterministic binding of explicit choices and
parameters. The retired rule-based scientific planner is not a supported mode or
fallback. Native Functions invokes explicit structured calls without a model.

### Planning modes, v3/v4, and compatibility

Application/CLI AI runs require an explicit primary `PlanningModelProfile`;
missing configuration fails before durable state creation. Explicit Planner
injection remains available for tests and integrations through the shared protocol.
A bare `AgentRuntime()` has no planner: new planning requires one, while prepared
execution, resume and cancel require no provider, model, SDK or credential.

Wire v4 is the default in `LLMPlanner` and application-owned LLM construction.
Wire v3 remains available as an explicit compatibility mode.
Its closed, registry-derived, tool-discriminated schema fixes the exact keyed
argument contract, with distinct request-input and upstream reference bindings.
Input names are restricted to the request; executable LLM literals are forbidden.
Reusable closed `$defs`/`$ref` schemas and a flat optional input/ref/null union
reduce repetition; the compact prompt retains the complete semantic catalog.
Schema-v2 output is not silently reinterpreted as v3.

Omitting `wire_mode` in `LLMPlanner(model)`, `planning_wire_mode` in
`ResearchAgentApplication`, or `--wire-mode` in LLM CLI runs selects v4 through
one shared default. Explicit `PlanningWireMode.V3` / `--wire-mode v3` selects
compatibility mode; explicit v4 remains supported. The application's `None`
sentinel distinguishes omission from conflicting explicit configuration.
There is no schema auto-detection, combined schema, automatic version switching,
v4-to-v3 hidden fallback, or cross-version recovery fallback. Failover retains
the selected wire mode. Explicit v3 prompt/parser/planner and plan identity
behavior remain compatible with the accepted v3 path.

```text
AgentRequest
→ full Registry-derived scientific catalog + semantic-v4 schema
→ one provider-neutral PlanningModel.complete() planning call
→ strict v4 parser
→ SemanticPlanCandidate
→ existing full-registry semantic compiler
→ existing strict AgentPlan
→ whole-plan preflight / AgentRuntime / PlanExecutor / verifier
```

### Direct Registry-derived planning

Default v4 offers every planner-visible registered tool directly. The LLM selects
exact tools and composes the scientific DAG in one planning call. There is no
preliminary capability-family model call. `PlanningScope(registry)` freezes exact
visibility and identity; a new tool needs its normal Registry metadata and
scientific contracts, not central family prose. Explicit historical family scopes
remain bounded scoring/reader compatibility, not execution authority.

The LLM owns language interpretation, scientific choices and unresolved semantic
ambiguity. Agent owns exact source binding, compatibility, compilation, preflight,
execution identities, verification and durability. Native defaults are offered
from the Registry; omission preserves those defaults, while explicit user values
remain exact. Engineering paths, digests and output roots are owner-bound.
Required declarations and scientifically ambiguous inputs still fail closed or
continue through existing typed prerequisites. No workflow completion, keyword
routing, first-match selection or hidden source fanout is added.

The old scope-selection live experiments and their exact-sequence fixtures are
retired. Accepted reports and read-only scorers/readers retain original meanings.
Explicit v3 remains supported; no silent conversion or fallback is introduced.

The semantic catalog/prompt presents tool purpose, consumer/producer ports,
request-source selectors, accepted upstream semantic types, lineage, scientific
choices/defaults/constraints, and request input names/basic types. Structured
input values are excluded (including paths, labels, conditions, checkpoints,
output roots, arrays, and nested values); the natural-language request itself
is passed to the model. The interface omits raw Python argument inventories,
execution member/result-field names, binding objects, `StepOutputRef`, and
reference-induced dependency serialization. The full scientific context of each
visible tool is retained, including feature-space layer, coordinate, and
semantics-metadata parameters. Payload
acceptance measures both scoped prompt/schema and the separately bounded compact
selection request. Full-catalog generation remains available for projection tests
and audits; it is not an automatic planning fallback.

Wire v4 contains only a plan/unsupported decision, step identities, selected
tools, semantic sources, and explicit control-only dependencies. The parser
retains closed shapes, duplicate-key/nonfinite rejection, and response/tree/
step/source safety limits. Names and interface projections are registry- and
request-derived, with no permanent hard-coded tool set. Semantic candidates do
not grant execution authority: compiler legality and whole-plan preflight are
still required.

### Scoped planning payload measurements

Offline measurements at the 20-tool baseline use `Inspect this scATAC dataset`
and one `input_path` input, compact UTF-8 JSON, and the existing Groq-compatible
Responses body wrapper. Stage A uses a 1,386-byte prompt, 693-byte schema and
2,256-byte body. These are measurements, not provider byte limits or
live-provider acceptance.

| Detailed visibility | Prompt bytes | Schema bytes | Body bytes |
| --- | ---: | ---: | ---: |
| Full 20-tool baseline | 18,888 | 11,517 | 32,074 |
| Processed inspection | 2,421 | 1,768 | 4,524 |
| Inspection + embedding analysis/evaluation | 5,507 | 4,199 | 10,357 |
| Raw preprocessing | 8,423 | 4,830 | 13,948 |
| Marker annotation | 2,603 | 1,808 | 4,746 |
| Exact external adoption | 3,145 | 1,843 | 5,371 |
| Differential accessibility | 6,645 | 3,144 | 10,456 |
| Raw preprocessing + marker annotation | 8,948 | 5,290 | 14,967 |

The last row measures visibility, not support for a new scientific composition.
Tests require scoped payload reduction and unchanged inspection payloads after
unrelated tool registration, without encoding speculative provider ceilings.
Selector recall and overall LLM planning quality remain separate benchmark work;
the bounded live transport evidence below does not establish general acceptance.

Scoped planning acceptance (2026-09-16, project `agent` Python environment):
83 focused scope/v4/recovery/provider tests passed; the Planner/orchestration,
provider, Application and benchmark regression passed 1,161 tests with three
existing warnings; affected raw/matrix/annotation integration passed 433 tests
with three guarded skips. The initial full run found 18 legacy scripted
pseudobulk-fixture failures because their single response was still a Stage-B
plan. Updating that one test helper to supply a scope response required no
production changes; all 39 pseudobulk tests then passed. Final complete lightweight
acceptance passed **3,899 tests, 83 skipped, seven existing warnings in 1,328.24
seconds (exit 0)**, all `RUN_*` gates disabled and no exclusions. This offline
acceptance made no live provider calls, production scientific recomputation, or
accepted-artifact mutation.

Subsequent guarded real Groq `openai/gpt-oss-120b` PLAN_ONLY acceptance resolved
the original inspection HTTP 413 blocker: S1 selected `processed_inspection`,
produced an `inspect_scATAC` AgentPlan and passed preflight in exactly two calls.
Its Stage-B body was 4,600 bytes versus the same Application request's offline
full-registry baseline of 32,309 bytes; these are not provider size limits.
S2 selected inspection and embedding families but proposed `dataset` as the
source channel for the neighbors `embedding` input. The compiler correctly
rejected `WRONG_SOURCE_PORT`. A read-only audit reproduced the live prompt/schema
fingerprints, confirmed complete scoped/full semantic parity, and classified this
as `LLM_SEMANTIC_MISTAKE`, requiring no production correction. Its repair hit
HTTP 429. S3 and S5 selected the intended raw/multi-family scopes but detailed
planning was rate-limited; S4 was rate-limited at selection. S6 safely rejected
RNA-only work. The six cases made 13 provider calls and zero scientific calls,
with no Stage-A retry or scope expansion. The live suite is partial, not passed
in full: HTTP 429 leaves LLM-quality evidence incomplete rather than establishing
an architecture failure. Evaluation artifacts remain separate and untracked.

### Static target-port projection and Groq compatibility

For each selected tool, provider-facing v4 projects legal target enums directly
from `ToolSpec.semantic_planning.consumer_ports`. The final source representation
is a closed outer object with target legality separated from the shared inner
source-kind discriminator:

```json
{
  "target": "dataset",
  "source": {"kind": "input", "input": "input_path"}
}
```

Inner variants are `{"kind":"input","input":"<request selector>"}`,
`{"kind":"step","step":"<producer step ID>"}`, or
`{"kind":"step_port","step":"<producer step ID>","source_port":"<port>"}`.
Input selectors are constrained to available request names, never values.
The selected producer's source-port compatibility remains a compiler check;
projecting target legality does not solve genuinely ambiguous source choices.
Tools with zero consumer ports accept only empty source arrays.

The first target-enum implementation put both `kind` and `target` into the
flat source alternatives inside Groq `anyOf`. Groq rejected the schema with
`discriminator_multiple_candidates`. Probes of outer-property factoring, enum
wrappers, explicit discriminator hints, and exact-pattern alternatives also
failed. The accepted nesting separates tool-specific target legality from the
inner `kind` discriminator, with shared closed definitions, no regex constraints,
and no provider-specific schema fork or semantic adapter behavior.

Schema version remains 4. The parser accepts historical flat v4 source payloads
as well as the nested provider shape, applying the same strict validation;
mixed or malformed shapes are rejected. Unknown targets fail early in the
parser, and the compiler retains authoritative `UNKNOWN_TARGET_PORT` defense
for directly constructed candidates. No new planner layer, workflow heuristic,
automatic workflow completion, or additional semantic inference was introduced.

### Provider abstraction, recovery, diagnostics, and benchmark

Immutable `PlanningModelProfile` describes deployment/model configuration;
`PlanningModelFactoryRegistry` constructs adapters only. OpenAI, Gemini, Groq,
and custom `PlanningModel` injection are supported. The factory does not inspect
intent, route, retry, repair, rank models, or execute science. No production
model is hard-coded, and credentials remain environment/provider concerns,
never profile, request, diagnostic, or benchmark data.

V3 retains `planning-recovery-v3`: one initial call, either one same-profile
transport retry for explicit transient provider failure or one complete
same-profile Plan repair for an objectively invalid candidate, and at most one
configured secondary-profile failover as the final call (three calls maximum).

Direct v4 uses the same bounded `planning-recovery-v3` coordinator policy:
one initial planning call, one eligible mutually exclusive retry or repair, and
at most one configured final-profile failover. The default total ceiling is three.
No classification call or extra recovery allowance is inserted. Explicit new use
of `planning-recovery-scoped-v4-v1` is rejected; historical records remain readable.
Retry and repair remain mutually exclusive, and final failover cannot recover again.
Actual provider invocation boundaries advance the counter; local projection or
model-construction failures do not consume provider calls. Built-in SDK
retries are disabled; custom models are responsible for hidden internal behavior.
Application-owned LLM construction enables this bounded path automatically.
Reliable HTTP 413 is terminal `PROVIDER_REQUEST_TOO_LARGE`, not retried or
repaired or treated as retryable HTTP 429 rate limiting.

Recovery is cancellation-aware and checkpoints sanitized diagnostics/decisions
before further calls. Only the final authoritative-preflight-passing plan is
durable. Failed candidates and raw responses are never the stored plan;
interrupted planning is not automatically replayed, and resume after plan
persistence is planner-free. This is separate from scientific same-step retry:
`AgentError.recoverable` retains its M5.3 static eligibility meaning.

V4 planning diagnostics retain schema 5, while v3 retains schema 3. New v4 calls
use the detailed-planning phase and preserve exact offered tool identities,
visibility and prompt/schema digests, call indices and policy ceiling. Historical
selection traces remain readable provenance. Cancellation and trace checkpoints
precede subsequent calls; checkpoint failure prevents dispatch. Accepted-plan
resume invokes no provider and does not replay interrupted planning.
Persisted diagnostics exclude raw prompts, structured input values/paths, provider responses,
exception prose, HTTP bodies/headers, request IDs, credentials, and tokens.
Run-state schema remains v3; v3 diagnostic and recovery behavior is unchanged.

The historical `benchmarks/planner/` track remains pinned to wire v3, including
replay, binding scoring and diagnostics. Its historical `--track scoped-v4` two-stage live/replay runner is retired;
read-only corpus scoring and original reports remain available; see [benchmark documentation](benchmarks/planner/README.md).
V4 correctness also remains covered by semantic-v4 acceptance tests.
The deterministic offline harness uses synthetic requests
and PLAN_ONLY with zero scientific calls. Historical report schema v4 separates hard
semantic correctness from canonical workflow conformance using structural,
nonpositional matching, and distinguishes first-attempt, transport-recovered,
repair-recovered, and configured-failover success. Unsafe provenance swaps,
invented bindings, lost parameters, broken artifact flow, and unsupported
substitutions fail even if preflight accepts their shape. Alternative valid
DAGs remain accepted. Live-provider availability is optional evidence, not an
offline acceptance dependency. Deterministic fallback, automatic model
routing/ranking, prompt-based routing, and tool filtering are not implemented.

## Current accepted validation and limitations

The v4 default-switch acceptance passed 821 focused tests, 1162 broad tests
with 3 skipped, and the separately gated DA PLAN_ONLY test. Live Groq
`openai/gpt-oss-120b` passed inspection, the canonical five-tool downstream
workflow, and feature-space planning with all six optional parameters while
omitting `--wire-mode`; diagnostics confirmed wire v4. All live attempts
executed zero scientific tools. Explicit `--wire-mode v3` reached Groq but
returned HTTP 413 / `PROVIDER_REQUEST_TOO_LARGE`. Its prompt/schema matched
the starting HEAD `9ac802593f2abd837cabf3f3efc1bc33fa3b4738` exactly, and offline
v3 compatibility passed. Live v3 success was unavailable under the current
provider request-size limit; this is a non-blocking provider limitation, not
a regression introduced by the default switch. Closeout conclusion:
`READY_TO_COMMIT_V4_DEFAULT_SWITCH`.

The accepted static target-port implementation baseline is
`c053c6543f839f72c11f36bcf2236a8fe822eb9a` (static target-port follow-up).
The following pre-push validation totals come from the completed follow-up's
acceptance record supplied at the documentation-consolidation checkpoint;
they are historical results for that follow-up. The committed code
and tests confirm the nested schema, early target validation, historical flat
compatibility, provider transport, and the then-default v3 behavior.

| Automated acceptance | Result |
| --- | --- |
| Five focused suites | 203 passed |
| Orchestration / providers / benchmarks | 1006 passed |
| Full lightweight regression | 1429 passed, 54 skipped |
| Independent JSON Schema payload checks | 7648 passed |
| `git diff --check` | Passed |

Separate live Groq smoke acceptance accepted a direct strict-schema probe,
application-level v4 inspection (`PLANNED`, zero scientific execution), and a
complete five-tool downstream PLAN_ONLY plan:
`inspect_scATAC` → `epizoo_embed_cells` → `build_cell_neighbors` →
`cluster_cells` → `compute_cell_umap`. No target-port failure occurred in that
accepted live verification. Earlier closeout used Groq `openai/gpt-oss-120b`
for inspection, complete downstream DAGs, canonical and optional-heavy transfer,
paired DA with covariates, grouped channels, scoped parameters, preflight, and
zero scientific execution. OpenAI/Gemini transported the same interface in
mocked tests; live checks were not run without credentials/configuration.

The subsequent feature-space semantic parity follow-up adds optional,
request-only mappings for `layer_key`, `feature_chrom_key`, `feature_start_key`,
`feature_end_key`, `coordinate_system`, and `semantics_metadata_key`. The existing
scientific validator retains conditional layer, coordinate, and metadata checks;
no compiler, scientific backend, or default wire-mode change was needed.
Offline acceptance passed 378 focused tests, 1119 broader orchestration/provider/
benchmark/application tests, and the separately enabled gated DA PLAN_ONLY test.
The final unchanged-tree acceptance pass also passed 283 focused checks.

Final live acceptance for this parity patch was completed manually in the server
terminal and reported by the user at closeout. Groq `openai/gpt-oss-120b`, with
explicit `--wire-mode v4`, passed inspection, the complete five-tool downstream
workflow above, and parameter-heavy feature-space validation using an existing
synthetic fixture with all six newly mapped parameters. The feature-space case
returned `status=PLANNED`, `run_status=PLANNED`, `error=null`, and only
`validate_scATAC_feature_space` in `tool_names`. All three checks were PLAN_ONLY
with zero scientific execution. This records live provider planning acceptance,
not biological-data or DA statistical acceptance. V3 was still the default at
that parity-patch checkpoint; the current default is v4.

Resolved interface issues are v3's model-authored mechanical binding burden
(addressed by v4), statically invalid target generation (constrained by schema
projection and rejected by the parser/compiler), and Groq's discriminator
incompatibility (resolved by nesting). Hosted models can still choose wrong
sources/source ports or emit incomplete or unsupported candidates; successful
smokes do not establish perfect repeated consistency. Explicit scoped inputs
resolve deterministic optional-scope ambiguity without solving every semantic
choice. V4 is the default LLM wire. These limitations are not executor/preflight,
allowlist, persistence, or recovery defects and do not justify workflow guessing.
Future hardening should follow new empirical failures or requirements, not a
pursuit of perfect hosted-model consistency. Provider availability, rate limits,
and authentication remain environment concerns.

M8.2 guarded real-data acceptance remains outstanding for lack of eligible local
human/mouse raw counts with genuine replicated conditions; the detailed audit
and deferred statistical scope are preserved below. M8.1's original guarded
real-data acceptance and M7.4's combined real-provider/EpiZoo demo were not run.
Previously accepted Fang2021 scientific runs and later live PLAN_ONLY checks
must not be conflated with those gates.

Still deferred: reporting-stage cancellation, installable console-script
packaging, stronger hostile-filesystem-race hardening, browser/web or multi-turn
UI (including Streamlit, Gradio, and a persistent REPL), interactive demo, richer
exports, transferred-label UMAP with explicit query provenance, per-class F1 or
confidence figures, SVG, and a separately constrained `ReportModel`/LLM-generated
scientific interpretation. Do not implement multi-agent architecture,
literature/ENCODE retrieval, RAG, cCRE perturbation, or variant interpretation
without a separately defined capability. Detailed nonblocking lifecycle
follow-ups remain beside their M5 contracts; their historical acceptance does
not imply those follow-ups were implemented.

## Milestone and Post-M9 development history

Milestones 1–9 and the Post-M9 interface-hardening cycle are complete, subject
to the explicitly guarded scientific acceptance gates above. This history
records capability introduction; the current contract supersedes interim
scope exclusions, registry sizes, and planning-version defaults.

| Milestone | Capability established |
| --- | --- |
| M1 | Validated EpiZoo backend with exact manual-pipeline parity |
| M2 | Reusable inspection/embedding tool layer and process-local model caching |
| M3 | Typed plans, immutable allowlist, safe sequential executor, references, verification, errors, bounded retries, traces, PLAN_ONLY |
| M4 | Provider-neutral natural-language `LLMPlanner`; Groq wire-v2 PLAN_ONLY acceptance |
| M5.1 | Opt-in durable state, execution lease, fingerprints, checkpointing, planner-free resume |
| M5.2 | Cooperative cancellation and separately persisted intent; run-state v2 |
| M5.3 | Error catalog, recovery dispositions, immutable policy provenance, run-state v3 |
| M6.1 | Neighbors, Leiden, UMAP from compact EpiZoo artifacts |
| M6.2 | Evaluation-only clustering metrics |
| M6.3 | Within-species reference-to-query label transfer |
| M6.4 | Fixed-annotation evaluation and confidence diagnostics |
| M7.1 | Verified compact AnalysisEvidence |
| M7.2 | Verified deterministic PNG visualization |
| M7.3 | Verified deterministic Markdown reports and attributed frozen facts |
| M7.4 | Python application, managed workspace, post-run composition, one-shot CLI; Phase II closeout |
| M8.1 | Raw feature provenance and exact replicate-aware sparse pseudobulk |
| M8.2 | Pinned edgeR DA, independent verification, compact figureless evidence/report |
| M9.1 | Calibrated hard-semantic offline Planner robustness benchmark |
| M9.2 | Structured sanitized planning diagnostics (v3 for wire v3; v4 for wire v4) |
| M9.2.5 | Immutable model profiles and adapter-only factory registry |
| M9.3 | Tool-discriminated planning wire v3 and composable semantic guidance |
| M9.4 | Bounded transport retry / full-plan repair / configured final failover |
| M9.4.5 | LLM-first new-run policy; explicit deterministic mode; provider-free resume/cancel |
| M9.5 | Final LLM robustness acceptance and Milestone 9 closeout |
| Post-M9 compatibility | Reusable closed v3 schemas, compact complete prompt, terminal HTTP 413 classification |
| Post-M9.1/M9.2 | Initially disconnected semantic candidate/compiler for authorized binding and dependency lowering |
| Post-M9.3 | Registry-attached authoritative metadata replaced central tool-specific compiler mappings |
| Post-M9.3.3 | Initially disconnected semantic wire-v4 schema/parser foundation |
| Post-M9.3.4 | Initially disconnected registry-derived semantic catalog/prompt and privacy tests |
| Post-M9.4.1 | Explicit typed opt-in v4 integration in `LLMPlanner`, preserving failover wire mode |
| Final interface closeout | Scoped optional binding, semantic recovery/diagnostics, generic provider transport, offline/live acceptance |
| CLI wire selection | Application/CLI v4 opt-in exposed; omission stays v3; deterministic conflicts rejected |
| Static target-port follow-up | Tool-specific target-enum projection and early parser defense |
| Groq compatibility correction | Nested target/source shape resolves competing discriminators; historical flat-v4 parsing retained |
| Feature-space semantic-v4 parity | Six optional feature-space mappings completed through reviewed registry metadata; offline and explicit-v4 Groq PLAN_ONLY acceptance |
| Semantic-v4 default migration | Shared v4 default for LLM/application/CLI planning; explicit v3 compatibility and v3 benchmark retained; omitted-wire Groq PLAN_ONLY acceptance |
| M10.1 | Phase II raw scATAC preprocessing foundation: versioned intake domain contract and manifest infrastructure |
| M10.2 | Read-only bounded FASTQ intake, declared 10x ATAC layouts, source reinspection, and M10.1 manifest population |
| M10.3 | Read-only bounded BAM intake through optional pysam/htslib, conservative assembly/barcode evidence, and source reinspection |
| M10.4 | Public raw-intake registry/semantic planning integration, deterministic publication, independent verification, and durable Runtime execution |
| M10.5 | Raw-intake evidence, deterministic figureless reports, and full Application execution/resume composition |
| M10.6 | Final raw FASTQ/BAM intake/preflight acceptance and Milestone 10 closeout; preprocessing remains M11 scope |
| M11.1a | Immutable species/reference bundle, exact genome/FAI/BED identities, and ordered full cCRE identity |
| M11.1b | Exact M10-bound library context, explicit barcode namespaces/interpretation, and whitelist resource identity |
| M11.1c | Joint contract/export review, documentation, and combined M11.1 closeout; execution remains M11.2+ scope |

M9 final offline acceptance covered inspection, embedding, downstream analysis,
clustering evaluation, label transfer/evaluation, pseudobulk, and both fixed-
artifact and raw-to-pseudobulk DA. It checked request/ref provenance,
dependencies, scientific parameter preservation, reference/query separation,
evaluation-only truth, alternative valid DAGs, terminal rejection, and PLAN_ONLY
zero execution. Benchmark report v4, diagnostic v3, and run-state v3 were kept.

Post-M9 acceptance checkpoints below preserve earlier validation provenance;
they are not competing current totals. V4 foundation measurements found
representative schemas about 80% smaller than v3 and complex downstream,
transfer, and DA responses about 61–73% smaller. V4 removed model-authored raw
argument dictionaries, binding discriminators, result-field names,
`StepOutputRef`, duplicated dependency/reference structures, and large nullable
optional inventories. The original mechanical failure class did not recur in
closeout live checks. Earlier omitted/incorrect sources were reduced by scoped-
input hardening; observed unknown targets motivated the later schema projection.

| Checkpoint | Accepted automated validation |
| --- | --- |
| Post-M9.1/M9.2 compiler | Focused 42; orchestration/providers/benchmarks 785; lightweight 1201 passed, 54 skipped; existing v3 planner 77 |
| Post-M9.3 registry | Focused 75; orchestration/providers/benchmarks 818; v3 planner 77; lightweight 1234 passed, 54 skipped |
| Post-M9.3.3 wire foundation | Wire 53; compiler/registry 75; v3 planner 77; orchestration/providers/benchmarks 871; lightweight 1287 passed, 54 skipped |
| Post-M9.3.4 prompt | Prompt 19; wire 53; compiler/registry 75; v3 planner 77; orchestration/providers/benchmarks 890; lightweight 1306 passed, 54 skipped |
| Post-M9.4.1 integration | V4 integration 26; v3 planner 77; semantic suites 147; orchestration/providers/benchmarks 916; lightweight 1332 passed, 54 skipped; production-runtime PLAN_ONLY zero scientific calls |
| Final interface closeout | Registry 23; compiler 57; prompt 21; wire 54; v4 planner 26; v4 recovery 11; v4 transport 7; v4 benchmark acceptance 30; v3 planner 77; M9 recovery 117; all benchmarks 69; lightweight 1388 passed, 54 skipped |

The early disconnected/compiler-only and no-live-acceptance descriptions applied
only at those checkpoints. V4 integration, semantic repair/diagnostics, and live
Groq acceptance are now complete; the static target-port/Groq correction was
followed by feature-space parity and the v4-default migration recorded above.
No scientific tool, strict internal plan, executor, runtime, persistence/resume,
cancellation, verification, recovery budget, or provider-specific semantic
engine was added by that correction.

## Detailed accepted contracts and scientific acceptance

The sections below retain precise APIs, scientific rules, artifact trust
boundaries, validation counts, environment observations, and deferred items.
Unless stated otherwise, a milestone's test counts describe its acceptance
checkpoint, not the latest regression total. Historical registry expansion was
2 tools in M2–M5, 5/6/7/8 in M6.1/6.2/6.3/6.4, 8 through M7, 10 in M8.1, and
11 in M8.2; the current inventory above is authoritative. Planning wire v2 was
the M4–M8 contract and was superseded by the current v4/default and v3/compatibility
interface without replacing `AgentPlan` or scientific execution contracts.

### Milestone 1 — EpiZoo cell embedding backend

The first validated vertical slice is complete:

raw scATAC-seq AnnData
→ validated sparse preprocessing
→ EpiZoo
→ reproducible cell embeddings

Validated on Fang2021:

- 2,000 mouse scATAC-seq cells
- output shape: `(2000, 512)`
- exact scientific parity with the manual EpiZoo pipeline
- deterministic inference with fixed truncation seed
- RTX 4090 peak GPU memory: ~10.9 GiB
- validated default batch size: 4

The validated implementation is:

`src/agent/tools/models/epizoo.py`

Do not modify this backend unless required to fix a verified bug or to support a clearly defined new capability.

### Milestone 2 — Standard scientific tool layer

Milestone 2 is complete and validated on Fang2021.

Validated tools:

1. `inspect_scATAC`
2. `epizoo_embed_cells`
3. process-local EpiZoo model caching

The validated flow is:

user/file input
→ structured scientific tool
→ validated backend
→ structured lightweight result

M2 deliberately scoped implementation to inspection and embedding. Natural-language
planning, annotation, clustering, UMAP, and reports were added in later milestones;
retrieval, RAG, and multi-agent orchestration remain outside current scope.

### Milestone 3 — Agent orchestration core

Milestone 3 introduced natural request representation, initial bootstrap
planning (now retired), typed executable plans, an
explicit immutable tool registry, safe sequential execution, dependency/output
references, orchestration verification, structured errors, bounded
same-argument retry, execution traces, and PLAN_ONLY mode.

M3 acceptance used the original inspection/embedding vocabulary; real
end-to-end acceptance exercised `inspect_scATAC` through `AgentRuntime`.
M4 subsequently supplied natural-language planning. The prohibition on arbitrary
Python and shell execution remains authoritative.

### Milestone 4 — Natural-language planning

Milestone 4 is complete. The validated planning flow is:

Natural-language request
→ `LLMPlanner`
→ provider-neutral `PlanningModel`
→ strict versioned planning wire schema
→ existing `AgentPlan`
→ existing `AgentRuntime`
→ full-plan preflight
→ executor/verifier

Optional OpenAI, Gemini, and Groq provider adapters generate plans only. They
receive no Python tool callables and cannot directly execute scientific tools.
`ToolRegistry` remains the executable allowlist, and full-plan validation occurs
before side effects. PLAN_ONLY executes zero tools. Executable argument values
come only from structured `AgentRequest.inputs` or an existing `StepOutputRef`,
not arbitrary LLM literals. The default runtime remains deterministic and
offline; external providers require explicit injection and configuration.

Real-provider acceptance passed with Groq using `openai/gpt-oss-20b`: a strict
schema v2 plan passed through `LLMPlanner`, `AgentPlan`, and AgentRuntime
PLAN_ONLY preflight while guarded scientific tool callables confirmed zero
execution.

### Milestone 5.1 — Durable run state and resume

Milestone 5.1 is complete and accepted. Durability is opt-in through
`AgentRuntime(..., run_store=...)`; the default runtime remains in-memory.
`PersistedRunState` records the durability-specific PLANNING, VALIDATED,
RUNNING, PLANNED, SUCCEEDED, FAILED, and INTERRUPTED lifecycle states together
with the request, plan, step results, errors, verification, and
trace/provenance. `RunStore` is the persistence boundary, and `FileRunStore`
stores versioned canonical JSON with SHA-256 integrity, a plan fingerprint,
optimistic revision checks, and atomic `fsync` plus `os.replace` updates.

Each run has a stable state-update lock and a separate full-lifecycle execution
lease. Verified successful steps are durably checkpointed before downstream
execution. `AgentRuntime.resume(run_id)` is planner-free and reuses the persisted
plan through the existing `PlanExecutor`, `ToolRegistry`, argument resolver, and
verifier; there is no duplicate execution engine. Persisted successes are
revalidated before reuse, including `StepOutputRef` restoration across restart.

Terminal `AgentRuntime.resume()` returns the immutable stored terminal result;
it does not itself rerun artifact verification. Nonterminal resume revalidates
successes before reuse, and downstream evidence/application composition freshly
verifies artifacts even after terminal resume.

PLAN_ONLY remains zero-execution across restart, terminal resume is idempotent,
and stale RUNNING scientific work is conservatively marked INTERRUPTED with no
automatic rerun when its outcome is unknown. Scientific tools, providers,
planners, registry, verifier, and retry semantics were not changed. Providers
receive neither filesystem nor persisted `RunStore` access.

Accepted validation:

- durability/resume: 29 passed
- canonical orchestration regression: 222 passed
- complete lightweight regression: 376 passed, 6 skipped

Deferred non-blocking follow-ups:

- type-exact canonical comparison for restored resolved arguments
- stricter persisted attempt-count provenance validation
- optional progress-phase enum cleanup
- unused timestamp-helper cleanup
- canonical JSON helper consolidation
- post-replace fsync/chmod ambiguity documentation
- stale lock-file cleanup
- stronger trusted-directory/symlink hardening if the store root becomes untrusted

### Milestone 5.2 — Cooperative cancellation and run lifecycle

Milestone 5.2 is complete and accepted. The public cancellation contract adds
`RunStatus.CANCELLED`, `RunLifecycleStatus.CANCELLED`,
`ErrorCategory.CANCELLATION`, `CancellationReceipt`, and
`AgentRuntime.cancel(run_id)`.

Durable cancellation intent is stored separately as
`<sha256(run_id)>.cancel.json` with its own schema version, canonical JSON,
SHA-256 corruption detection, and atomic temporary write, `fsync`,
`os.replace`, and directory `fsync`. Cancellation uses the short per-run state
lock and never acquires the execution lease or increments the main run-state
revision. Duplicate requests preserve the original request timestamp;
malformed, corrupt, or unsupported sidecars fail closed.

Cancellation is cooperative and does not force-kill processes, threads, GPU
kernels, or tools. An already-started scientific call finishes, its returned
result follows normal `verify_step()` validation, and verified success is
durably checkpointed before cancellation takes effect. After cancellation is
observed, no next scientific attempt starts, cancellation before retry prevents
the retry, and pending downstream steps become SKIPPED. Existing failure
evidence is preserved, while a stale RUNNING step with an unknown outcome
remains INTERRUPTED.

Run and resume retain exclusive ownership of the execution lease, while cancel
may record intent during that lease. The separate sidecar avoids main-revision
conflicts, and the short state lock arbitrates cancellation against terminal
commit. Cancellation wins over a normal PLANNED, SUCCEEDED, or FAILED commit if
its intent linearized first; if terminal commit linearized first, cancel returns
ALREADY_TERMINAL. Terminal states remain immutable, and terminal CANCELLED
resume invokes neither planner nor scientific tools.

Cancellation never routes PLAN_ONLY through scientific execution. PLAN_ONLY
remains zero-tool across run, cancel, restart, and resume.

M5.2 introduced persisted run-state schema version 2 (superseded by M5.3 v3).
Valid Milestone 5.1 version-1
records remain readable and are checked against the committed Milestone 5.1
lifecycle, error-category, and trace-event vocabularies. Loading v1 does not
rewrite it; the next legitimate update wrote v2 at M5.2 and now writes v3.
A v1 record cannot contain
v2-only cancellation semantics.

Accepted validation:

- cancellation-focused: 46 passed
- canonical orchestration regression: 268 passed
- complete lightweight regression: 422 passed, 6 skipped

Deferred non-blocking follow-ups:

- tighter boundary-specific validation for legal CANCELLED state shapes
- direct PLAN_ONLY cancellation-requested resume test
- simultaneous no-owner cancel plus resume test
- synchronized concurrent cancel/terminal-commit race test
- execution-level unreadable-sidecar I/O simulation
- stronger single-test end-to-end cancellation trace coverage
- optional multiprocess cancellation race coverage
- future atomic JSON helper consolidation
- stronger trusted-directory/symlink hardening if the store root becomes untrusted
- post-`os.replace`/`fsync` ambiguity documentation

### Milestone 5.3 — Production error classification and recovery policy

Milestone 5.3 is complete and accepted with non-blocking follow-ups. It keeps
the existing `PlanExecutor` bounded retry loop as the only same-step retry
engine and adds explicit, versioned error and recovery semantics around it.

#### Public recovery semantics

`RecoveryDisposition` provides:

- `NO_AUTOMATIC_RECOVERY`
- `SAME_STEP_RETRY_ELIGIBLE`
- `RESUME_WITH_COMPATIBLE_RUNTIME`
- `USER_ACTION_REQUIRED`
- `MANUAL_RECONCILIATION`

`AgentError.recoverable` means static same-step retry eligibility only. It does
not mean general resumability, nonterminality, or user fixability. Dynamic retry
decisions remain separate and are recorded in RECOVERY trace events.

#### Error classification

The broad `ErrorCategory` set remains unchanged, while stable codes distinguish
planning, resource, environment, persistence, and execution failures. Unknown
codes fail closed. Generic `TypeError` and `ValueError` are not automatically
treated as user mistakes. CUDA out-of-memory and other reliably identifiable
resource failures are classified explicitly, and provider failures use
sanitized provider-neutral codes where structured information permits.

Arbitrary raw tool or provider exception messages are not persisted. Verifier
exception presentation is sanitized without changing scientific verification
logic.

#### Retry behavior

Retry preserves identical validated scientific values. Each attempt receives a
fresh canonical-equivalent argument copy, so nested mutation by one attempt
cannot affect another. Retry exhaustion preserves the underlying error and
records `retry_exhausted`, `attempts`, `max_attempts`, and the policy
fingerprint. Verification failures are not automatically retried, and
cancellation observed before a retry continues to suppress that retry.

#### Recovery-policy provenance

New durable EXECUTE runs persist an immutable schema-v3 policy snapshot before
scientific execution. It contains the catalog version, effective maximum
attempts, planned tool identities, tool recovery/classifier versions, sorted
retryable error-code sets, and a canonical fingerprint.

Resume reconstructs the current effective policy and rejects semantic drift
before scientific execution. An incompatible resume invokes no new scientific
tools, does not call the planner, and does not mutate or terminalize the stored
run; it requires a compatible runtime.

#### Legacy and persistence behavior

Persisted run-state schema is now version 3. Valid historical v1/v2 terminal
states remain readable, and historical PLAN_ONLY remains zero-tool. Nonterminal
legacy v1/v2 EXECUTE records without authoritative recovery provenance are
rejected before new scientific execution; current registry state is never used
to fabricate historical policy. Historical decoding remains distinct from new
current-schema state creation.

Current schema-v3 `AgentError` records require `recoverable` and
`recovery_disposition` to be semantically consistent. Contradictory persisted
fields are corruption rather than being silently normalized. New states cannot
spoof a historical `source_schema_version` to bypass v3 invariants, and
`FileRunStore` must not successfully create a record it cannot read back.

#### Safety invariants

- arbitrary Python and shell execution remain prohibited
- LLM providers plan only and cannot directly execute tools
- `ToolRegistry` remains the executable allowlist
- batch size, device, dtype, truncation, model, and overwrite settings are never automatically changed
- stale RUNNING scientific work is never automatically rerun
- required checkpoint failure still stops downstream execution
- PLAN_ONLY remains zero scientific execution
- Milestone 5.2 cancellation semantics remain unchanged

Accepted validation:

- focused Milestone 5.3: 38 passed
- orchestration/provider unit tests: 408 passed
- canonical orchestration regression: 306 passed
- complete lightweight regression: 460 passed, 6 skipped

Deferred non-blocking follow-ups:

- interrupted-before-plan recovery-disposition inconsistency
- direct catalog-version drift regression
- explicit `StepOutputRef` plus mutable-list retry regression
- minor remaining `RunStore` I/O normalization gaps
- stronger catalog call-site enumeration coverage

### Milestone 6.1 — Downstream EpiZoo embedding analysis

Milestone 6.1 is complete and accepted.

The accepted downstream artifact flow is:

EpiZoo embeddings `.npy` plus ordered cell IDs
→ `*.neighbors.h5ad`
→ `*.neighbors.clustered.h5ad`
→ `*.neighbors.clustered.umap.h5ad`

These compact, copy-on-write artifacts preserve exact cell order and versioned
provenance. They contain `obsm["X_epizoo"]`, sparse neighbor graphs, Leiden
labels, and 2D UMAP coordinates, but not the original million-dimensional
scATAC feature matrix. User input and upstream artifacts are never modified.

Accepted scientific defaults:

- neighbors use all 512 EpiZoo dimensions through `use_rep="X_epizoo"`,
  `n_neighbors=15`, Euclidean distance, Scanpy UMAP-style connectivity, and
  `random_seed=0`
- clustering uses Leiden only, resolution `1.0`, igraph flavor, the weighted
  graph, no resolution sweep or label-informed selection, and `random_seed=0`
- UMAP uses two dimensions, `min_dist=0.5`, `spread=1.0`, spectral
  initialization, and `random_seed=0`

Milestone 6.1 preserves the existing orchestration and lifecycle contracts.
Only registered scientific tools execute; arbitrary Python and shell remain
prohibited. Executable planner arguments still come only from
`AgentRequest.inputs` or `StepOutputRef`, and the LLM planner cannot invent
executable literals. Whole-plan preflight remains authoritative, PLAN_ONLY
executes zero tools, and downstream tools are
nonretryable by default. Durable resume revalidates artifacts before restoring
downstream references, cancellation behavior is unchanged, and raw scATAC
matrices are never densified.

The new recovery-policy identities are:

- `build-cell-neighbors-v1`
- `cluster-cells-v1`
- `compute-cell-umap-v1`

Existing recovery identities and the global error-policy catalog version are
unchanged.

Accepted validation:

- focused Milestone 6.1: 182 passed
- canonical orchestration regression: 318 passed
- complete lightweight regression: 506 passed, 6 skipped

Real production-path acceptance ran the complete five-tool Fang2021 workflow
for 2,000 cells on an RTX 4090. All steps succeeded and verified in about 64.4
seconds with about 10.9 GiB peak allocated GPU memory. The final EpiZoo
representation was `(2000, 512)`, the UMAP was `(2000, 2)`, Leiden produced 21
clusters, cell order was exact, the input file was unchanged, and terminal
resume plus acceptance artifact revalidation reran no scientific tools.

Non-blocking environment notes from acceptance: the installed Louvain package
emits a `pkg_resources` deprecation warning, Scanpy notes that Louvain is
superseded by Leiden, and the installed TBB version disables Numba's TBB
threading layer. Milestone 6.1 uses Leiden, and these warnings did not affect
acceptance.

### Milestone 6.2 — Quantitative clustering evaluation

Milestone 6.2 is complete and accepted. Its public scientific API is:

```python
evaluate_cell_clustering(
    analysis_path,
    reference_h5ad_path,
    label_key,
    output_dir,
    *,
    cluster_key="leiden",
    overwrite=False,
)
```

The accepted scientific direction is strictly:

unsupervised clustering
→ supervised evaluation

Ground-truth annotations are used only during evaluation. They never affect
neighbors, Leiden resolution, clustering, UMAP, parameter optimization,
cluster selection, or upstream reruns. Milestone 6.2 performs no resolution
sweep, label-informed clustering, metric-guided optimization, or automatic
best-clustering selection.

Evaluation accepts valid Milestone 6.1 clustering- or UMAP-stage artifacts and
opens the reference AnnData backed and read-only. It reads the exact ordered
cell IDs and selected `obs[label_key]` only; the raw scATAC `.X` matrix is never
materialized or densified. Cell count, identity, uniqueness, and order must
match exactly. There is no cell intersection, reordering, sorting, subset
alignment, or silent dropping. Reference annotations require at least two
classes as a v1 scientific-validity rule, while a one-cluster prediction
remains valid.

The tool calculates exactly:

- Normalized Mutual Information (NMI)
- Adjusted Rand Index (ARI)
- Adjusted Mutual Information (AMI)
- Homogeneity

NMI and AMI explicitly use `average_method="arithmetic"`. No additional
evaluation metric is part of Milestone 6.2.

The persisted artifact is strict, atomic, overwrite-protected JSON named
`<analysis-stem>.clustering_metrics.json`. It records resolved source paths,
label and cluster keys, cell/class/cluster counts, the four metrics, sklearn
backend/version, arithmetic averaging, cell-order validation, and SHA-256
digests of the scientifically relevant ordered cells, normalized ordered
reference labels, normalized ordered predicted labels, and canonical
Milestone 6 analysis provenance. It does not hash the complete reference
`.h5ad` and does not contain complete cell-ID or label vectors, matrices,
embeddings, graphs, UMAP coordinates, or AnnData objects.

The deterministic evaluation workflow is:

inspect
→ embed
→ neighbors
→ cluster
→ evaluate

UMAP is intentionally omitted because it is unnecessary for clustering
metrics. Whole-plan preflight, the registered-tool allowlist, arbitrary
Python/shell prohibition, PLAN_ONLY zero-tool behavior,
and cancellation semantics remain authoritative. Executable values still
come only from `AgentRequest.inputs` or `StepOutputRef`; the LLM planner cannot
invent literals. When omitted, `cluster_key="leiden"` comes from the Python API
default rather than a planner-generated literal.

Evaluation verification strictly reopens the JSON report, rereads the compact
analysis artifact and selected backed reference annotation, revalidates exact
cells/order, recomputes all relevant fingerprints, independently recomputes all
four sklearn metrics, and checks report/result/recomputed consistency using
`rel_tol=1e-12` and `abs_tol=1e-12`.

On nonterminal durable resume, a completed evaluation is revalidated before
reuse. Changed reference labels, predicted clusters, or relevant analysis
provenance and missing/corrupt reports or source artifacts are detected. A
successfully verified result is restored without invoking the evaluation tool
again. Existing terminal-resume behavior is unchanged.

The new recovery identity is `evaluate-cell-clustering-v1`, with no retryable
error codes. Existing recovery identities and the global error-policy catalog
version are unchanged.

Accepted validation:

- Milestone 6.2 focused: 194 passed
- new direct/integration/lifecycle tests: 45 passed
- canonical orchestration regression: 329 passed
- complete lightweight regression: 556 passed, 6 skipped

Real acceptance reused the fixed Milestone 6.1 clustering for 2,000 Fang2021
cells with `label_key="celltype"`; no EpiZoo/CUDA rerun or label-informed
parameter tuning occurred. Evaluation found 20 reference classes and 21 Leiden
clusters: NMI `0.8642463249536162`, ARI `0.746014277040041`, AMI
`0.8591719263671213`, and Homogeneity `0.854796248075491`, using scikit-learn
1.9.0 and arithmetic averaging. Independent sklearn recomputation reproduced
all values, exact cell identity/order passed, durable nonterminal resume reused
the verified evaluation without rerunning it, and both source files remained
byte-identical.

Milestone 6.2 introduced no new environment warning. The non-blocking
Louvain/`pkg_resources`, Scanpy Louvain deprecation, and TBB/Numba notes from
Milestone 6.1 remain unchanged and did not affect acceptance.

### Milestone 6.3 — Reference-to-query cell-label transfer

Milestone 6.3 is complete and accepted. Its public scientific API is:

```python
transfer_cell_labels(
    reference_embedding_path,
    reference_cell_ids_path,
    reference_h5ad_path,
    reference_label_key,
    query_embedding_path,
    query_cell_ids_path,
    query_h5ad_path,
    output_dir,
    *,
    reference_species,
    query_species,
    reference_checkpoint_path,
    query_checkpoint_path,
    n_neighbors=20,
    metric="euclidean",
    min_confidence=0.0,
    overwrite=False,
)
```

The accepted label-transfer workflow is:

```text
annotated reference scATAC
→ inspect reference
→ reference EpiZoo embedding ┐
                               ├→ reference-to-query label transfer
query scATAC                  │
→ inspect query            │
→ query EpiZoo embedding ──────┘
```

Transfer operates directly in the original validated 512-dimensional EpiZoo
embedding space. It does not use PCA, UMAP, Leiden, clustering, centering,
standardization, batch correction, learned projections, approximate neighbors,
or reference subsampling.

The exact CPU backend uses scikit-learn chunked pairwise distances with bounded
working memory, `n_jobs=1`, and no backend auto-switching or random scientific
stage. Accepted defaults are `n_neighbors=20`, Euclidean distance, uniform
plurality voting, and `min_confidence=0.0`. Neighbor ordering is deterministic:
distance ascending, then reference row index ascending, including ties at the
kth boundary. There is no automatic reduction of k.

Confidence is the winning vote count divided by `n_neighbors`. A prediction is
assigned only when one label has a unique plurality and confidence is at least
`min_confidence`. Exact top-vote ties remain unassigned, with a missing
`predicted_label` and retained confidence. Assignment state is stored separately
in `prediction_status`; `"unassigned"` is not a reserved biological label.
There is no distance weighting, lexicographic tie break, class-frequency
correction, or label-guided parameter tuning.

Reference annotations are read only from the selected reference `.obs` column.
They must be nonmissing, nonblank text or categorical text labels without
leading or trailing whitespace and must contain at least two classes. Numeric,
boolean, and arbitrary-object labels are rejected, while accepted biological
label text is preserved exactly. Query ground-truth labels are neither required
nor available to the production transfer path.

Milestone 6.3 v1 is within-species only. Both species must be supported by
EpiZoo and equal. Reference and query checkpoint paths are canonicalized, must
exist, and must resolve to exactly the same file. The approximately 5.2 GB
checkpoint is not fully hashed. Within the Agent workflow, verified embedding
results and `StepOutputRef` bindings provide species and checkpoint provenance;
externally supplied embeddings do not gain cryptographic historical proof that
the stated checkpoint produced them.

Canonical digests protect both embedding contents, both ordered cell-ID
sidecars, ordered reference labels, and the fixed EpiZoo model configuration.
Embedding digests cover a versioned schema, shape, dtype, and row-major float32
contents through chunked memory-mapped reads. The raw reference and query h5ad
files are not fully hashed, and transfer neither accesses nor densifies their
raw scATAC `.X` matrices.

The compact, atomic annotation artifact is:

```text
<query-stem>.label_transfer.h5ad

n_obs = query cells
n_vars = 0
X = None

obs_names = exact ordered query cell IDs
obs["predicted_label"]
obs["prediction_confidence"]
obs["prediction_status"]
uns["agent_milestone6_label_transfer"]
```

It contains no raw scATAC matrix, source embedding matrix, neighbor list,
distance matrix, complete reference-label vector, Leiden label, UMAP coordinate,
or graph matrix. Writing is overwrite-protected, temporary-file validated,
atomically installed, and fsynced. The final annotation-file SHA-256 is stored
in the lightweight tool/durable step result, not inside the same H5AD artifact,
where it would be self-referential.

LLM planning can compose the existing native transfer dependencies:

```text
inspect_reference → embed_reference ┐
                                      ├→ transfer
inspect_query     → embed_query     ┘
```

Both embedding steps receive the same structured species and checkpoint
configuration. Transfer receives actual upstream species, checkpoint path,
embedding path, and ID-sidecar path through `StepOutputRef`. Optional scientific
arguments are omitted unless present in structured request inputs.
Whole-plan preflight, the executable allowlist, and PLAN_ONLY
zero-tool behavior remain authoritative. The LLM cannot invent executable
paths, species, checkpoint, label key, k, metric, confidence threshold, or
defaults.

The verifier intentionally does not rerun the full kNN calculation. It checks
the final annotation SHA, compact structure, exact query order,
label/status/confidence consistency, assignment counts and rate, current
reference vocabulary, all source and model digests, species and canonical
checkpoint compatibility, and scientific parameters/backend/provenance. On
nonterminal resume, changed embeddings, IDs, reference labels, or missing or
corrupt annotations fail revalidation. A valid completed transfer is restored
without rerunning kNN; terminal resume behavior is unchanged.

The new recovery identity is `transfer-cell-labels-v1`, with no retryable error
codes. All previous recovery identities and the global error-policy catalog
version remain unchanged.

Accepted validation:

- Milestone 6.3 focused: 205 passed
- all orchestration unit tests: 345 passed
- canonical orchestration regression: 350 passed
- complete lightweight regression: 612 passed, 6 skipped

Real acceptance used a seed-0, label-independent split of 2,000 Fang2021 cells:
1,400 annotated reference cells and 600 disjoint query cells, with each subset
returned to original source order. The reference label key was `celltype`; the
production query h5ad contained no `celltype` column. Held-out query labels
existed only in the acceptance harness and were unavailable to `AgentRequest`,
the planner, both embedding tools, transfer, and the production verifier.

All five production steps succeeded on their first attempt and passed
verification in about 61.65 seconds. Transfer itself took about 0.90 seconds,
durable revalidation took about 0.92 seconds without reinvoking any tool, and
peak allocated GPU memory was about 10.8 GiB. No Leiden, UMAP, clustering
evaluation, or parameter tuning occurred.

Using the unchanged defaults, 596 of 600 query cells were assigned, for an
assignment fraction of `0.9933333333`. Held-out descriptive evaluation performed
only after artifact finalization and production verification gave overall
accuracy `0.905`, assigned-only accuracy `0.9110738255`, and macro-F1
`0.8615679910` across 20 true query classes and 19 assigned predicted classes.
Median confidence was `1.0`, with median confidence `1.0` for correct assigned
predictions and `0.6` for incorrect assigned predictions. These metrics did not
choose the split, reference, k, metric, confidence threshold, or any rerun.

A second transfer using the same persisted embeddings and defaults produced
identical biological predictions, assignment statuses, confidence values, and
scientific provenance. SHA-256 before/after checks confirmed that the reference
and query subsets, both embeddings, both ID sidecars, and original Fang2021
source were unchanged.

Milestone 6.3 introduced no new blocking environment issue. The existing
non-blocking Louvain/`pkg_resources`, Scanpy Louvain deprecation, and TBB/Numba
warnings remain unchanged and did not affect acceptance.

### Milestone 6.4 — Annotation evaluation and confidence diagnostics

Milestone 6.4 is complete and accepted. Its public scientific API is:

```python
evaluate_cell_annotation(
    annotation_path,
    ground_truth_h5ad_path,
    ground_truth_label_key,
    output_dir,
    *,
    overwrite=False,
)
```

Milestone 6.4 evaluates an already-fixed valid Milestone 6.3 annotation.
Ground truth is evaluation-only: it never affects EpiZoo embedding, reference
selection, k, metric, confidence threshold, voting, assigned/unassigned state,
transfer reruns, clustering, or UMAP.

The accepted metrics are assignment rate (`assigned_count / n_cells`), overall
accuracy (`correct_assigned_count / n_cells`, with unassigned cells counted as
incorrect), assigned-only accuracy (`correct_assigned_count / assigned_count`),
and macro-F1. Assigned-only accuracy is JSON `null` when no cell is assigned;
undefined confidence subsets also use `null`, never NaN or a fabricated zero.
Ground-truth biological classes define the fixed macro-F1 class set,
`zero_division=0`, and structural unassigned predictions count as errors without
becoming a biological class. Assigned predicted classes absent from query
ground truth remain valid predictions and count as errors where appropriate.

Milestone 6.4 v1 reports only descriptive confidence medians across all cells,
assigned cells, correct assigned predictions, and incorrect assigned
predictions. It performs no threshold optimization, ECE, calibration fitting,
ROC thresholding, or alternate assignment generation. The persisted report also
contains deterministic per-ground-truth-class support, true positives,
precision, recall, and F1 in first-occurrence ground-truth order.

The confusion summary is rectangular. Rows are ground-truth biological classes;
columns are observed predicted ground-truth classes in ground-truth order,
observed external predicted biological classes in first-prediction order, and a
final structural-unassigned column. Structural unassigned uses a null-labeled
descriptor and cannot collide with a legitimate biological label such as
`"unassigned"`.

Ground-truth AnnData is opened backed and read-only. Evaluation reads only exact
ordered `obs_names` and the selected `obs[ground_truth_label_key]`; raw `.X` is
never accessed or densified. Cell identity and order must match exactly, with no
intersection, sorting, reordering, subset alignment, silent dropping, or label
normalization. Ground-truth labels must be valid biological text, and a single
ground-truth class is valid.

Input annotations must retain the accepted Milestone 6.3 schema, type, stage,
and provenance, with `n_vars = 0`, `X = None`, and exactly
`predicted_label`, `prediction_confidence`, and `prediction_status` in `obs`.
The strict, deterministic, atomic, fsynced, overwrite-protected report is:

```text
<annotation-stem>.annotation_evaluation.json
artifact type: agent.cell-annotation-evaluation
schema version: 1
```

It records counts, metrics, confidence and per-class diagnostics, rectangular
confusion counts, validation/provenance, and software/backend metadata. It does
not contain complete cell-ID, ground-truth, prediction, status, or confidence
vectors, embeddings, or raw matrices. Serialization rejects NaN, infinity, and
duplicate object keys, and the temporary report is strictly validated before
atomic publication.

The direct scientific dependency boundary is the fixed M6.3 annotation plus
ordered ground-truth labels. Provenance protects the complete annotation-file
SHA-256, canonical M6.3 annotation provenance, ordered query IDs, ordered ground
truth and predicted labels, prediction statuses, and ordered confidence values.
Milestone 6.4 intentionally does not rehash reference/query EpiZoo embeddings or
checkpoint contents, which remain M6.3 responsibilities, and it does not hash
the complete ground-truth H5AD.

The M6.4 acceptance recorded standalone and chained fixed-annotation evaluation.
That evaluation capability and its rule-based planning recipe are retired; the
historical record retains their original source/verification boundaries. Current
native annotation, transfer and clustering evaluation retain their separate owners.

For a direct transfer dependency, the verifier requires both annotation path
and annotation SHA-256 to equal the verified transfer result. Standalone
evaluation validates the current M6.3 artifact but cannot prove its historical
EpiZoo/checkpoint origin.

Evaluation is inexpensive enough for the verifier to reopen both sources and
fully recompute cell/order validation, counts, assignment rate, overall and
nullable assigned accuracy, macro-F1, confidence and per-class diagnostics,
rectangular confusion counts, and all M6.4 provenance digests. Report, result,
and recomputed floats use `rel_tol=1e-12` and `abs_tol=1e-12`.

On nonterminal durable resume, completed evaluation is fully revalidated.
Changed predictions, statuses, confidence values, annotation provenance, ground
truth, or missing/corrupt reports and sources are rejected. Valid evaluation is
restored without invoking `evaluate_cell_annotation` again; terminal-resume
semantics remain unchanged.

The new recovery identity is `evaluate-cell-annotation-v1`, with no retryable
error codes. All previous identities and the global error-policy catalog version
remain unchanged.

Accepted validation:

- Milestone 6.4 focused: 219 passed
- full orchestration unit suite: 370 passed
- canonical orchestration regression: 375 passed
- complete lightweight regression: 673 passed, 6 skipped

Real acceptance reused the frozen accepted Milestone 6.3 annotation without
EpiZoo inference, CUDA, transfer rerun, or tuning. Exact seed-0 query order and
the annotation SHA were verified for 600 held-out Fang2021 cells. Evaluation
found 20 ground-truth classes and 19 assigned predicted classes: 596 cells were
assigned and 4 unassigned, with 543 correct and 53 incorrect assigned
predictions. Assignment rate was `0.9933333333333333`, overall accuracy `0.905`,
assigned accuracy `0.9110738255033557`, and macro-F1 `0.8615679910000722`.
Median all-cell, assigned, and correct-assigned confidence were `1.0`; median
incorrect-assigned confidence was `0.6`. These reproduced the frozen M6.3
descriptive oracle and did not tune transfer behavior. Production verification
passed, and durable nonterminal resume preserved one evaluation invocation with
zero planner calls.

Milestone 6.4 introduced no new blocking environment issue. Existing
Louvain/`pkg_resources`, Scanpy Louvain deprecation, and TBB/Numba warnings
remain non-blocking; deliberate duplicate-ID negative tests also emit expected
AnnData warnings.

### Milestone 7.1 — Verified Analysis Evidence

Milestone 7.1 is complete and accepted. Its public API is:

```python
build_analysis_evidence(
    run_result: AgentRunResult,
    output_dir: str | Path,
    *,
    registry: ToolRegistry,
    overwrite: bool = False,
) -> AnalysisEvidenceResult
```

```python
verify_analysis_evidence(
    run_result: AgentRunResult,
    evidence_path: str | Path | AnalysisEvidenceResult,
    *,
    registry: ToolRegistry,
) -> VerificationResult
```

Only successful, non-PLAN_ONLY `AgentRunResult` objects are eligible. Evidence
construction and verification both require a fresh `verify_run()` and a fresh
topological `verify_step()` for every step. Existing `StepOutputRef` and
resolved-argument bindings are checked as part of that boundary. Scientific
callables are never invoked by evidence construction or verification, and a
terminal resume does not bypass fresh artifact verification.

Schema v1 began with compact, explicit whitelisted projections for the eight
M7 tools; M8 added projections for feature validation, pseudobulk, and DA.
Unsupported future tools fail closed, and arbitrary
future result fields are not automatically exposed. The evidence layer does not
scan arbitrary output directories and excludes embeddings, cell-ID and label
vectors, UMAP coordinates, confidence arrays, AnnData objects, raw scATAC
matrices, and other large scientific payloads.

The persisted artifact is:

```text
analysis_evidence.json
artifact_type: agent.analysis-evidence
schema_version: 1
```

Persistence uses canonical deterministic JSON, rejects duplicate keys and
nonfinite numbers, validates the temporary artifact, fsyncs the file, installs
it with atomic `os.replace`, fsyncs the directory, protects against accidental
overwrite, and returns the final evidence-file SHA-256. This digest is
authoritative for the evidence file itself. Evidence does not imply universal
whole-file cryptographic hashing of every scientific artifact: some existing
artifacts have authoritative digests, while others are protected by existing
structural, provenance, and content verifier logic. Schema v1 records that
distinction explicitly.

Milestone 7.1 is downstream of orchestration and introduces no scientific-tool
registration. M7.1 retained the then-existing eight-tool registry. There
is no new recovery identity, recovery-policy change, planning-schema change,
RunStore-schema change, orchestration change, provider change, or EpiZoo change.
It introduces no visualization, narrative generation, or LLM exposure of
scientific payloads. Visualization is provided separately by Milestone 7.2,
while LLM narrative / `ReportModel` integration remains later work and
deterministic reports are supplied by M7.3.

Accepted validation:

- focused Milestone 7.1: 30 passed
- canonical orchestration regression: 375 passed
- complete lightweight regression: 703 passed, 6 skipped

The lightweight integration path is:

```text
tiny sparse H5AD
→ AgentRuntime
→ inspect_scATAC
→ successful AgentRunResult
→ build_analysis_evidence
→ verify_analysis_evidence
```

It requires no network, API key, GPU, checkpoint, or EpiZoo inference. Guarded
scientific callables also proved that evidence construction and verification
execute zero scientific tools.

### Milestone 7.2 — Verified Scientific Visualization

Milestone 7.2 is complete and accepted. Its public API is:

```python
build_analysis_visualizations(
    run_result,
    evidence,
    output_dir,
    *,
    registry,
    overwrite=False,
)
```

```python
verify_analysis_visualizations(
    run_result,
    evidence,
    visualization,
    *,
    registry,
)
```

Both a successful `AgentRunResult` and its `AnalysisEvidence` are required.
The accepted trust boundary is:

1. freshly verify `AnalysisEvidence`;
2. strictly load the verified evidence;
3. derive the exact supported figure set;
4. read only artifact paths explicitly bound by evidence;
5. derive deterministic plotting data and domain-separated digests;
6. render or verify the visualization bundle.

No arbitrary artifact or directory scanning is permitted. Build narrows source
races with a second fresh evidence verification and source projection before
publication. Verification freshly rederives the expected figures and plotting
metadata without rerendering PNG bytes.

#### Exact v1 figures

Milestone 7.2 v1 produces exactly:

1. UMAP by Leiden cluster;
2. an NMI / ARI / AMI / Homogeneity bar chart;
3. an annotation-evaluation raw confusion matrix.

Transferred-label UMAP, per-class F1 figures, confidence figures, SVG,
LLM narrative reporting, and interactive UI are deferred; deterministic
reporting is supplied by M7.3. Transferred-label UMAP
requires a future explicit provenance binding between the query UMAP and the
exact query embedding/cell-ID source used by label transfer; matching cell IDs
alone is intentionally insufficient.

The UMAP presentation reads only ordered `obs_names`, `obsm["X_umap"]`, and
`obs["leiden"]` from the verified compact UMAP H5AD. It does not access `.X`,
`obsm["X_epizoo"]`, neighbor graphs, or raw scATAC. Coordinates and cell order
are unchanged: there is no jitter, subsampling, or coordinate transformation.
Leiden categories use first-occurrence order, a fixed versioned palette with a
deterministic extension rule, deterministic cell-count-based point sizing, and
fixed presentation parameters.

Clustering metrics come directly from verified Milestone 7.1 evidence in the
fixed order NMI, ARI, AMI, and Homogeneity. The chart uses a fixed `[-1, 1]`
axis and zero reference line and performs no ranking, parameter comparison, or
selection.

The annotation confusion figure strictly presentation-reads the exact
Milestone 6.4 report referenced by evidence. It uses persisted raw counts,
preserves exact row and column order, and retains structural unassigned as the
final column. It performs no prediction, threshold, calibration, normalization,
or scientific optimization.

#### Visualization bundle and rendering

The persisted bundle is:

```text
analysis_visualizations/
├── figures/
│   └── NNN_<figure-kind>_<step-hash>.png
└── visualization_manifest.json
```

The manifest has artifact type `agent.analysis-visualizations` and schema
version 1. It binds run/request/plan identity, the authoritative evidence path
and SHA-256, the exact expected figure set, producing scientific steps,
explicit evidence artifact bindings, plotting-data digests, plotting-spec
version, PNG SHA-256 values, dimensions and DPI, and the
Matplotlib/NumPy/Agg/font renderer contract. It does not persist UMAP coordinate
arrays, complete label vectors, duplicated confusion matrices, embeddings,
AnnData, or raw matrices.

Rendering uses direct Matplotlib `Figure` plus `FigureCanvasAgg`, with no global
pyplot dependency, Scanpy plotting wrapper, seaborn, Plotly, or Pillow. Version
1 is PNG-only and uses fixed plotting parameters and timestamp-free metadata.
Actual PNG bytes are SHA-256 hashed. Rendering is deterministic within the
recorded renderer, font, and software contract; universal byte-identical output
across arbitrary Matplotlib or font environments is not claimed.

`verify_analysis_visualizations()` freshly verifies evidence, checks manifest
schema/type/status and source identities, reopens only explicit verified source
artifacts, rederives the exact figure set and plotting-data/specification
digests, and validates PNG SHA-256, signature, dimensions, names, and exact set.
Missing, extra, renamed, tampered, and source-drifted figures fail closed.
Neither build nor verification invokes a registered scientific callable.

Publication uses a staged bundle, file and directory `fsync`, and the manifest
as completion marker. `overwrite=False` protects existing results. Failed new
publication leaves no completed bundle; overwrite uses conservative
backup/rollback behavior, failed replacement preserves the previous valid
bundle, and rollback failure fails closed. Nonempty-directory replacement is
not claimed to be universally atomic.

Milestone 7.2 remains downstream of orchestration and introduces no
`ToolRegistry` entry, recovery identity, planning-schema change, RunStore
change, provider change, scientific-tool change, EpiZoo change, or dependency.
M7.2 retained the then-existing registry and planning wire v2. Milestone 7.1
evidence remains the authoritative trust boundary.

Accepted validation:

- focused Milestone 7.2: 27 passed
- combined Milestone 7.1 + 7.2 report tests: 57 passed
- canonical orchestration regression: 375 passed
- complete lightweight regression: 730 passed, 6 skipped

Default validation required no network, API key, provider, GPU, checkpoint, or
EpiZoo inference. Guarded registry callables proved that visualization build
and verification execute zero scientific tools.

Deterministic scientific reporting is provided separately by Milestone 7.3.
Transferred-label UMAP remains deferred until explicit query-artifact
provenance binding exists, and LLM interpretation and an interactive Agent UI
or demo remain later work.

### Milestone 7.3 — Verified Deterministic Scientific Report

Milestone 7.3 is complete and accepted. Its public API is:

```python
build_analysis_report(
    run_result,
    evidence,
    output_dir,
    *,
    registry,
    visualization=None,
    overwrite=False,
)
```

```python
verify_analysis_report(
    run_result,
    evidence,
    report,
    *,
    registry,
    visualization=None,
)
```

`AgentRunResult` and `AnalysisEvidence` are required; `AnalysisVisualizations`
is optional, and `ToolRegistry` is explicitly caller supplied. Reporting remains
post-run and outside `AgentPlan`.

The accepted trust boundary is:

1. freshly call `verify_analysis_evidence()`;
2. strictly load the verified evidence;
3. optionally freshly call `verify_analysis_visualizations()`;
4. require exact run, request, plan, and evidence identity binding;
5. construct a frozen report-fact projection;
6. generate deterministic Markdown;
7. optionally copy every verified PNG byte-for-byte;
8. persist a strict report manifest;
9. verify the report through exact regeneration.

The report layer executes no scientific tools, browses no arbitrary files,
reopens no arbitrary H5AD or scientific evaluation artifact, and does not
recompute metrics, inspect UMAP geometry or image pixels, tune or rerun an
analysis, or infer a missing scientific stage.

#### Report artifacts and frozen facts

The persisted bundle is:

```text
analysis_report/
├── analysis_report.md
├── report_manifest.json
└── figures/              # only when visualization is supplied
```

The manifest identity is:

```text
artifact_type: agent.analysis-report
schema_version: 1
report_spec_version: 1
```

It binds run/request/plan identity, the evidence path and authoritative
SHA-256, optional visualization-manifest identity and SHA-256, ordered sections
and fact records, the fact-projection SHA-256, section-to-fact bindings, figure
bindings, Markdown SHA-256, and report generator/spec identity. It contains no
embeddings, coordinates, label vectors, matrices, AnnData, or duplicated
confusion arrays.

Each frozen fact has a stable identifier such as `F0001`, assigned in evidence
topological step order and frozen per-tool field order. Every record contains
its source step, tool, field, and exact value. Unknown future evidence fields
do not silently appear, and every rendered scientific value originates from
this frozen projection. These compact attributed facts form the safe substrate
for a future constrained `ReportModel`.

#### Conditional sections and scientific wording

The current fixed conditional section order extends M7.3 with the M8 sections:

1. Analysis Summary
2. Dataset
3. EpiZoo Representation
4. Clustering and UMAP
5. Clustering Evaluation
6. Cell Annotation
7. Annotation Evaluation
8. Regulatory Feature Space (added by M8.1)
9. Replicate-aware Pseudobulk (added by M8.1)
10. Replicate-aware Differential Accessibility (added by M8.2)
11. Figures
12. Methods / Analysis Parameters
13. Provenance and Reproducibility

Sections appear only when their verified source exists. Inspection-only reports
are valid; clustering without evaluation has no clustering-evaluation claims;
annotation without evaluation has no accuracy claims; and no visualization
input means no Figures section or figure claims. Multiple same-kind steps
remain in deterministic workflow order.

Version 1 reports verified facts only, including cell and feature counts,
embedding dimensions, cluster counts and resolution, NMI/ARI/AMI/Homogeneity,
assignment counts and rates, accuracy, macro-F1, verified figure identities,
analysis parameters, and provenance. It does not claim that results are well
separated, excellent, reliable, biologically meaningful, or demonstrate
conservation, and introduces no arbitrary performance thresholds. Numeric
values retain their exact representation; nullable values such as
`assigned_accuracy` remain undefined/`null`, never zero.

#### Visualization, verification, and persistence

Visualization is optional. When supplied, every verified Milestone 7.2 figure
is copied in exact figure order. Source and copied PNG bytes and SHA-256 values
must match, captions use fixed factual templates, and figures are never redrawn
or interpreted. Evidence/visualization identity mismatch fails closed.

`verify_analysis_report()` freshly verifies evidence and any required
visualization, checks exact source identities, and regenerates the frozen fact
projection, section order, captions, figure bindings, exact UTF-8 Markdown, and
canonical manifest. It validates Markdown SHA-256 and byte equality, copied PNG
SHA-256 and equality with the verified source PNG, and rejects missing, extra,
renamed, or modified artifacts. Verification invokes zero scientific
callables. Unlike PNG rendering, Markdown is verified through exact byte
regeneration rather than heuristic review.

Publication uses a staging directory; fsyncs report, figure, and directory
contents; and treats the manifest as the completion marker. `overwrite=False`
protects existing results. `overwrite=True` uses conservative backup and
replacement, restores a previous valid report when replacement fails where
possible, and reports rollback failure explicitly and fail-closed. Universal
atomic replacement of a nonempty directory is not claimed.

Milestone 7.3 introduces no `ToolRegistry` entry, `AgentPlan` integration,
planning-schema change, RunStore change, recovery identity, provider change,
scientific-tool change, Milestone 7.1/7.2 semantic change, EpiZoo change, or
dependency. At this milestone the registry had eight tools and planning wire
was v2; RunStore remains v3.

Milestone 7.3 v1 contains no LLM-generated narrative. Future scientific
interpretation should use a separate constrained `ReportModel` that consumes
only compact report facts with stable fact IDs. Application composition was
completed in M7.4; interactive UI/demo and richer
export formats remain future directions if justified.

Accepted validation:

- focused Milestone 7.3: 29 passed
- combined Milestone 7.1–7.3 report tests: 89 passed
- Milestone 7.3 offline integration: 3 passed
- canonical orchestration regression: 375 passed
- complete lightweight regression: 762 passed, 6 skipped

Default acceptance requires no network, API key, provider, GPU, checkpoint, or
EpiZoo inference. Guarded registry callables proved that Milestone 7.1–7.3
post-run reporting invokes zero scientific tools.

### Milestone 7.4 — End-to-End Research Agent Application

Milestone 7.4 is complete and accepted. It closes Milestone 7 / Phase II with
the first coherent application flow:

```text
natural-language scientific request
→ constrained planning
→ verified durable execution
→ verified evidence
→ verified visualization when supported
→ verified deterministic scientific report
→ compact user-facing application result
```

The completed reporting and application stack is:

```text
M7.1 — Verified Analysis Evidence
M7.2 — Verified Scientific Visualization
M7.3 — Verified Deterministic Scientific Report
M7.4 — End-to-End Research Agent Application
```

#### Application API and result contracts

The public service is:

```python
ResearchAgentApplication(
    workspace_root,
    *,
    planner=None,
    primary_planning_profile=None,
    recovery_planning_profile=None,
    planning_model_factory_registry=None,
    planning_recovery_policy=None,
    planning_wire_mode=None,
    registry=None,
    executor=None,
)
```

It exposes `run(request)`, `resume(run_id)`, and `cancel(run_id)`. The
application constructs and owns its `FileRunStore` beneath the approved
workspace. Scientific execution remains exclusively in the existing
`AgentRuntime`; the application composes accepted public APIs and contains no
second planner, executor, verifier, scientific pipeline, or cancellation state
system.

Application-owned AI runs require an explicit primary LLM profile. Explicit
Planner injection supports tests and integrations, without a built-in scientific
rule planner or fallback. Missing LLM configuration is rejected before durable
run-state creation. Prepared execution, resume and cancel need no model configuration.

The immutable JSON-safe application schemas are:

- `ApplicationStatus`: PLANNED, SUCCEEDED, FAILED, CANCELLED
- `ApplicationStage`: RUNTIME, EVIDENCE, VISUALIZATION, REPORT, COMPLETE
- `ArtifactReference`: artifact type, path, and SHA-256
- `ApplicationError`: sanitized stable code, message, and stage
- `ApplicationResult`: application/run identity, application and runtime
  statuses, workspace, authoritative `AgentRunResult`, compact artifact
  references, and optional application error

Artifact references never contain embeddings, matrices, UMAP coordinates,
cell vectors, AnnData, or loaded report contents. `AgentRunResult` remains the
authoritative source of planner, preflight, scientific, verification, recovery,
and cancellation errors. The application error layer is deliberately thin;
stable codes include `APP_REQUEST_INVALID`, `APP_WORKSPACE_INVALID`,
`APP_OUTPUT_CONFLICT`, `APP_COMPOSITION_ACTIVE`, `APP_EVIDENCE_FAILED`,
`APP_VISUALIZATION_FAILED`, and `APP_REPORT_FAILED`. Arbitrary raw exception
strings are not exposed through JSON-facing `ApplicationError` values.

#### Workspace and configuration contract

The managed layout is:

```text
<workspace>/
├── run_state/
└── runs/
    └── <full-sha256-of-run-id>/
        ├── composition.lock
        ├── scientific/
        ├── evidence/
        ├── visualizations/
        └── report/
```

Raw request and run IDs never become filesystem path components. Managed names
are fixed, each run uses the complete SHA-256 of its run ID, canonical paths
must remain beneath the approved root, and managed symlinks and unexpected file
types are rejected. The application consumes only exact artifact paths returned
by accepted APIs; it does not scan directories to discover scientific results.
The implementation assumes a trusted local workspace and does not claim full
protection against a hostile actor concurrently changing the filesystem.

Scientific values—input/reference/query H5AD paths, species, checkpoint,
device, labels, and explicit scientific parameters—remain structured
`AgentRequest.inputs`. The application owns run-state and scientific,
evidence, visualization, and report output roots. Before planning it creates a
new effective `AgentRequest` containing the trusted scientific `output_dir`;
the caller's immutable request is not modified. Reserved output-root fields and
application-level `overwrite=True` are rejected. This preserves the existing
argument-provenance boundary and prevents an LLM from inventing output paths.

Post-run composition has a per-run, local, nonblocking `flock` covering:

```text
evidence
→ visualization capability/build
→ deterministic report
→ final verification
```

Concurrent composition for the same run fails safely with
`APP_COMPOSITION_ACTIVE`. This lock is neither distributed nor a new durable
state machine and does not modify `AgentRuntime` execution-lease semantics.

#### Composition, PLAN_ONLY, resume, and cancellation

Only a successful executed `AgentRunResult` enters post-run composition:

1. M7.1 evidence is built or freshly verified and reused.
2. supported visualization kinds are queried explicitly.
3. M7.2 visualizations are built or verified and reused when applicable.
4. an empty capability result proceeds normally to a figureless M7.3 report.
5. the M7.3 report is built or verified and reused.
6. final report verification must pass before application success.

If a visualization kind is supported, visualization build or verification
failure is fatal; it is never silently downgraded to a figureless report.

PLAN_ONLY returns `ApplicationStatus.PLANNED` with the validated `AgentPlan`
and preflight verification preserved in `AgentRunResult`. It executes zero
scientific tools and creates no evidence, visualization, or report.

`ResearchAgentApplication.resume(run_id)` calls the planner-free
`AgentRuntime.resume(run_id)` and deterministically recovers the same hashed
workspace. Terminal successful scientific steps are not rerun. Post-run reuse
is exact:

```text
valid existing artifact → verify and reuse
missing artifact → build
tampered/mismatched artifact → fail closed
partial/conflicting destination → output conflict
```

There is no silent overwrite, hidden repair, in-place mutation, application
manifest, or reporting cache. A new request/workspace is the v1 regeneration
path.

`cancel(run_id)` delegates directly to `AgentRuntime.cancel()`. Existing
cooperative semantics remain authoritative: active scientific calls are not
force-killed, and a cancelled scientific run creates no evidence,
visualization, or report. Reporting-stage cooperative cancellation remains
deferred.

#### Visualization capability and CLI

The new public M7.2 query is:

```python
get_supported_visualization_kinds(
    run_result,
    evidence,
    *,
    registry,
)
```

It freshly verifies the accepted evidence boundary, uses the same authoritative
figure mapping as M7.2 construction, returns deterministic workflow-ordered
kinds, and returns an empty tuple for a legitimate figureless workflow. It
invokes zero scientific callables and performs no artifact discovery.
`build_analysis_visualizations()` remains strict and still rejects calls with
no supported figure.

The standard-library `argparse` CLI is:

```text
PYTHONPATH=src python -m agent run ...
PYTHONPATH=src python -m agent resume ...
PYTHONPATH=src python -m agent cancel ...
```

It emits compact deterministic JSON. Exit code 0 means success or planned; 2
means invalid CLI/application/provider configuration; 3 means runtime or
durable-state failure; 4 means a cancelled application result; and 5 means
postprocessing failure. Since M9.4.5, new runs default to LLM planning with
explicit provider/model configuration. Prepared execution, resume and cancel
need no provider setup. OpenAI, Gemini and Groq adapters are supported, but
provider secrets remain environment-only and never become CLI arguments,
request inputs, durable state, application results, or output. M9 subsequently
added profile/factory-based application construction while keeping provider
adapters separate from semantic planning. Installable console-script packaging
remains deferred.

#### Safety invariants, demo, and acceptance

Natural-language planning retains all accepted boundaries. Executable values
come only from `AgentRequest.inputs` or `StepOutputRef`; providers receive
sanitized tool/schema data and no Python callables; whole-plan preflight
remains authoritative; and `ToolRegistry` remains the
executable allowlist. “Generate a report” names application postprocessing, not
a scientific tool. Arbitrary Python and shell execution remain prohibited.

Milestone 7.4 introduced no scientific tool, registry identity, planning-schema
change, RunStore-schema change, recovery identity, executor/verifier semantic
change, runtime semantic change, provider semantic change, EpiZoo change,
dependency, ReportModel, or LLM-generated scientific narrative. At M7.4 the
registry had eight tools and planning wire was v2; RunStore remains v3.

The historical M7.4 demo exercised the dedicated embedding/graph/clustering
pipeline that has since been retired. Its acceptance totals below record that
checkpoint, not an executable current example. Current demonstrations use the
[native scATAC guide](docs/guides/native-scatac-analysis.md) or
[Native Functions guide](docs/guides/native-functions.md), retaining the selected
native function's graph/representation and shared evidence/result owners.

Accepted validation:

- focused application service: 19 passed
- workspace: 8 passed
- CLI: 7 passed
- Milestone 7.4 integration: 3 passed
- combined Milestone 7.1–7.4 reporting/application: 128 passed
- canonical orchestration regression: 375 passed
- complete lightweight regression: 801 passed, 6 skipped

Default acceptance required no network, provider API key, GPU, checkpoint, or
real EpiZoo inference. The lightweight integration exercised the real
application, runtime, RunStore, downstream CPU tools, reporting composition,
and verification. Downstream scientific steps ran once; reporting plus terminal
resume did not increase their invocation counts. Optional real-provider plus
real-EpiZoo Fang2021 acceptance remains guarded/deferred and was not required.

Nonblocking future work is reporting-stage cooperative cancellation, optional
real-provider/EpiZoo acceptance, installable console-script packaging, stronger
hostile-filesystem-race hardening, browser or multi-turn UI, and a separately
scoped constrained `ReportModel`. None is part of Milestone 7.4.

### Milestone 8.1 — Feature-space and replicate-aware pseudobulk foundation

Milestone 8.1 is complete and accepted. Regulatory accessibility analysis now
returns to the immutable raw scATAC H5AD rather than treating compact M6/M7
artifacts as a regulatory feature matrix.

Its public scientific APIs are:

```python
validate_scATAC_feature_space(
    input_path,
    output_dir,
    *,
    matrix_source,
    matrix_semantics,
    species,
    genome_assembly,
    coordinate_source,
    layer_key=None,
    feature_chrom_key=None,
    feature_start_key=None,
    feature_end_key=None,
    coordinate_system=None,
    semantics_metadata_key=None,
    overwrite=False,
)

build_replicate_pseudobulk(
    feature_space_path,
    replicate_key,
    group_key,
    condition_key,
    output_dir,
    *,
    group_source,
    group_annotation_path=None,
    covariate_keys=(),
    overwrite=False,
)
```

Feature validation accepts only sparse CSR/CSC `X` or an explicitly named
sparse layer. The structured request must assert one of fragment counts,
insertion counts, binary accessibility, or normalized/continuous signal;
normalized/continuous input is explicitly ineligible for pseudobulk. Fragment
and insertion identity is never inferred from values. An optional configured
raw `uns` field may corroborate the declaration and must agree exactly. Binary
accessibility is additionally content-validated as exact zero/one values. All
accepted matrices must be finite, nonnegative, and integer-valued.

M8.1 v1 supports only human/hg38 and mouse/mm10. Coordinates are optional:
`coordinate_source="none"` is valid and explicitly recorded. When coordinates
come from named `.var` columns, column identities, coordinate system, values,
and ordered digest are strictly validated and provenance-bound. Coordinates
are never parsed from feature names or otherwise inferred.

The canonical schema-v1 feature-space JSON manifest records the complete source
H5AD SHA-256, resolved matrix source/layer, declared semantics and assertion
source, species/assembly, exact dimensions/storage/dtype/nnz, ordered cell and
feature digests, canonical sparse-matrix digest, optional coordinate digest,
software versions, and a domain-separated feature-space identity. It contains
no complete cell, feature, coordinate, or matrix vectors. The raw file is
hashed before and after validation and is never modified.

Pseudobulk metadata semantics are strict. `replicate_key` is biological
replicate/subject identity and may span conditions. The exact unit is
`(group, replicate, condition)`. Replicate, condition, and covariates always
come from raw `.obs`. Group comes only from raw `.obs` or the fixed
`predicted_label` of an accepted M6.3 annotation. Verified annotation groups
require exact raw cell identity/order and every cell assigned; arbitrary H5AD,
CSV, Leiden, intersection, sorting, reordering, and silent dropping are
prohibited. Covariates are preserved only when constant within each
replicate-condition pair. M8.1 imposes no later DA design/rank/replication rule.

Aggregation is exact sparse SUM only. Units are ordered by first occurrence in
the authoritative source cell order, no low-cell unit is removed, and every
cell is assigned once. Pseudobulk IDs use a domain-separated canonical digest
of the authoritative feature-space identity plus group, replicate, and
condition. Production aggregation uses chunked sparse membership-matrix
multiplication with checked int64 accumulation and a checked overflow fallback.
It performs no normalization, cell or feature filtering, feature intersection,
sorting, reindexing, remapping, liftOver, or coordinate inference.

The schema-v1 pseudobulk artifact is:

```text
<source-stem>.replicate_pseudobulk.h5ad

rows = first-occurrence-ordered (group, replicate, condition) units
columns = exact original ordered regulatory features
X = sparse CSR int64 SUM counts
layers/obsm/obsp/varm/varp/raw = empty

obs:
  group, replicate, condition
  n_cells, first_cell_index, library_size
  covariate_000... in requested order

var:
  exact feature IDs
  optional exact chrom, start, end only when supplied

uns:
  agent_milestone8_pseudobulk = schema-v1 provenance
```

The artifact provenance binds the feature manifest and identity, raw source,
matrix semantics and assertion source, species/assembly, metadata keys and
optional M6.3 annotation digest, ordered source metadata and unit assignments,
feature identity/order, optional coordinates, exact pseudobulk matrix, counts,
library sizes, aggregation settings, validation flags, and software versions.
The complete artifact SHA-256 remains in the lightweight result/durable step
result to avoid a self-referential file digest.

Verification never invokes either new scientific callable. It independently
rehashes and reconstructs the raw feature space and metadata, deterministic
unit order and IDs, cell counts, first-cell positions, covariates, features,
coordinates, and library sizes. Every pseudobulk SUM is recomputed with Python
integer row maps, an algorithm distinct from production sparse matrix
multiplication, and compared exactly row by row as canonical CSR. Source and
artifact files are checked for mutation across verification. No complete
matrix densification is permitted.

LLM planning can compose:

```text
validate_feature_space
→ build_pseudobulk
```

The second step receives `feature_space_path` through `StepOutputRef`. All
other executable values come from structured `AgentRequest.inputs`; the LLM
planner receives descriptions and schemas but no executable Python callable.
Whole-plan preflight, RunStore schema v3, durability, cancellation, and bounded
recovery semantics remain authoritative. PLAN_ONLY
executes zero scientific tools.

The recovery identities are `validate-scatac-feature-space-v1` and
`build-replicate-pseudobulk-v1`, both with no automatically retryable
scientific codes. Durable resume independently revalidates a completed feature
manifest/raw source before restoring its reference; changed or missing evidence
blocks downstream pseudobulk. Cancellation observed after feature validation
prevents pseudobulk invocation, and semantic recovery-policy drift is rejected
before new scientific execution.

AnalysisEvidence and deterministic reports remain schema v1 with explicit
additive support for both tools. Existing envelope/grammar and M1–M7 behavior
remain unchanged. M8.1 has no supported visualization kind, so the application
correctly produces a verified figureless report. The complete M7.4 application
path, terminal resume, and post-run artifact reuse are supported.

Accepted validation:

- focused M8.1 and adjacent integration/regression selection: 239 passed
- canonical orchestration/provider/lifecycle regression: 405 passed
- complete lightweight regression: 832 passed, 6 skipped
- realistic backed-sparse acceptance: 1,024 cells by 50,000 features, backed
  CSC raw input, 64 pseudobulks, exact production plus independent verification,
  with CSR/CSC densification methods guarded against invocation

The realistic acceptance required no network, provider API key, GPU, model
checkpoint, or biological dataset. No local Fang2021/raw scATAC source was
available, so guarded real-data M8.1 acceptance was not performed. Existing
nonblocking Louvain/`pkg_resources`, Scanpy Louvain deprecation, TBB/Numba, and
duplicate-test-ID warnings remain unchanged and do not affect M8.1.

M8.1 does not implement edgeR, TMM, differential accessibility, DA feature
filtering, genomic annotation, motif analysis, regulatory interpretation, or
any later Milestone 8 capability. Future coordinate-dependent interpretation
must fail closed when coordinates are absent, and binary-accessibility
pseudobulk must not silently enter a sequencing-count DA model.

### Milestone 8.2 — Replicate-aware differential accessibility

Milestone 8.2 is complete with guarded real-data acceptance outstanding because
no scientifically eligible local dataset was available. Its public scientific
API is:

```python
run_replicate_differential_accessibility(
    pseudobulk_path,
    group_value,
    condition_key,
    numerator_condition,
    denominator_condition,
    design_type,
    output_dir,
    *,
    covariates=(),
    overwrite=False,
)
```

The production `ToolRegistry` contains exactly eleven scientific tools. The new
recovery identity is
`run-replicate-differential-accessibility-edger-ql-v1`; execution has one actual
attempt and no M8.2 scientific/backend error is automatically retryable.
M8.2 did not change planning wire v2; current planning versions are documented
above. RunStore remains schema v3.

The authoritative scientific input is a verified Milestone 8.1 sparse int64
SUM-count pseudobulk. DA never uses individual cells as replicates. Independent
designs require at least two disjoint biological replicates per condition and
emit `DA_LOW_REPLICATION` when either side has exactly two. Paired designs
require at least three complete biological pairs. One-cell pseudobulk units are
retained and emit `DA_ONE_CELL_PSEUDOBULK`. Selection, exclusion reasons,
ordered categorical/numeric covariates, condition coding, numeric design,
contrast, rank, estimability, and residual-DF checks are fixed by M8.2-A.

The two-condition contrast is numerator minus denominator, with optional
ordered additive categorical or numeric covariates.

The fixed M8.2-B backend uses R 4.6.1, Bioconductor 3.23, edgeR 4.10.4,
BiocManager 1.30.27, limma 3.68.5, locfit 1.5.9.12, statmod 1.5.2, and lattice
0.23.1 in the isolated `agent-edger` runtime. It applies condition-based
`filterByExpr`, subsets with recalculated library sizes, TMM normalization,
robust edgeR v4 `glmQLFit`/`glmQLFTest`, and BH correction. Users and planners
cannot provide R code, formulas, shell strings, backend paths, or statistical
parameters. The compact DA H5AD is figureless and contains no count matrix,
duplicated counts, graph, embedding, or large result table outside `.var`.

Authoritative verification is independent of production M8.2 code. It first
rehashes and independently verifies the M8.1 feature-space/raw-source binding
and exact pseudobulk SUMs. A separate Python implementation reconstructs all
M8.2 preparation identities and digests. The separately SHA-pinned
`src/agent/orchestration/r/edger_ql_verify_v1.R` script independently reruns the
same frozen edgeR contract without sourcing or invoking the production R
script. Exact structural/discrete/digest comparisons, tolerance-bounded edgeR
numeric comparisons, independent Python BH recomputation, exact package-stack
compatibility, and before/after source/artifact hashes are required.

LLM planning can compose supplied pseudobulk → DA or raw scATAC → feature
validation → pseudobulk → DA. Each step consumes its exact selected source;
`StepOutputRef` carries a generated pseudobulk into DA. At M8.2
the LLM planner used wire v2; current v3/v4 planning preserves the request/ref
executable-value boundary. PLAN_ONLY
starts neither Python science nor R.

Verified DA success is durably checkpointed. Nonterminal resume independently
revalidates the source and artifact and reuses the result without reinvoking
production DA. Drift or an incompatible R stack blocks reuse; stale RUNNING
work requires manual reconciliation. Cooperative cancellation before DA starts
prevents it; cancellation during R lets the current call finish, verify, and
checkpoint before cancellation becomes authoritative.

AnalysisEvidence schema v1 adds only compact verified comparison, design,
warning, filtering/normalization/backend/version, artifact, and digest facts.
It excludes feature statistics, sample vectors, designs, normalization vectors,
and peak lists. The deterministic schema-v1 report adds a factual
"Replicate-aware Differential Accessibility" section. No M8.2 visualization,
significant-peak selection, interpretation, or causal claim is generated; the
application path is a verified figureless report.

Accepted validation:

- focused M8.2-A/B/C plus registry/planner selection: 244 passed
- adjacent reporting/application regression: 132 passed
- adjacent M8.1 regression: 27 passed
- canonical orchestration/provider/lifecycle regression: 503 passed
- complete lightweight regression: 903 passed, 54 skipped

The guarded local-data audit did not identify a valid supported dataset. Local
Fang2021 and PBMC count data lack a genuine two-condition replicate design; the
local BMMC candidate has real donors and conditions but stores normalized
continuous mixed GEX/ATAC values rather than eligible raw accessibility counts;
the replicated rice heat-shock dataset is outside the human/mouse contract. No
metadata was fabricated, no external data was downloaded, and real-data M8.2
acceptance remains an explicit review gate.

Deferred scope includes binary-accessibility inference, DESeq2, limma-voom,
mixed models, multi-condition contrasts, interactions, time courses,
effect-size shrinkage, adaptive filtering, user-configurable edgeR parameters,
peak-to-gene or genomic annotation, motifs, pathways, regulatory networks,
volcano/MA plots, biological interpretation, perturbation analysis, and
mutation analysis.

### Milestone 10.1 — Raw scATAC intake contract and common infrastructure

M10.1 is complete and accepted. Phase II has started toward raw scATAC
preprocessing capabilities with a standalone intake domain contract and manifest
infrastructure in `src/agent/tools/data/raw_scatac_manifest.py`.

| Versioned identity | Accepted value |
| --- | --- |
| Manifest artifact | `agent.raw-scatac-intake`, schema version `1` |
| Intake contract | `raw-scatac-intake.v1` |
| Future FASTQ route | `fastq-to-cell-by-ccre.v1` |
| Future BAM route | `bam-to-cell-by-ccre.v1` |

These route identities describe future execution contracts; they do not imply
implemented processing. Readiness is a scientific intake state, separate from
run/step success. A future inspection may succeed while truthfully reporting
an input as unready or invalid. Group and aggregate readiness are derived
deterministically from validated findings, with precedence:

`INVALID` > `UNSUPPORTED` > `NEEDS_USER_INPUT` > `READY_WITH_REPAIRS` > `READY`.

The manifest preserves findings even when a higher-priority state wins.
Structured issue severity and readiness effect are separate fields; severity
alone does not determine readiness. Required information, preparation
requirements, and normal downstream prerequisites are separate concepts.
Unresolved required information blocks readiness. Supported preparation
requirements can yield `READY_WITH_REPAIRS`; ordinary downstream work such as
alignment and target-reference provision does not itself downgrade `READY`.

Source genome assembly and target genome assembly are separate scientific
concepts. Supported model-oriented targets are `hg38` for human and `mm10` for
mouse. A source BAM assembly must not be inferred from species, filename, or
chromosome naming alone. FASTQ has no source genomic coordinate assembly by
default and may target hg38/mm10 directly through future alignment. An assembly
mismatch establishes a harmonization requirement, not proof that a supported
harmonization route exists. Mismatch alone does not imply `READY_WITH_REPAIRS`:
unresolved route admissibility requires user input, supported admissibility
requires explicit route-matched evidence, and an evidenced unsupported route
yields `UNSUPPORTED`, subject to readiness precedence. M10.1 validates supplied
contract evidence; it does not establish route feasibility by processing files.

Barcode provenance, barcode identity scope, and optional namespace metadata are
separate. Deterministic group-local barcode identity scope is allowed; absent
namespace metadata alone does not prevent readiness. Identical barcode strings
across independent groups do not imply identical cells. Unresolved identity
scope remains a required-information condition; namespace labels do not silently
merge groups or resolve ambiguous scope.

Inspection coverage explicitly records bounded/sample scope, limits, and stop
conditions. Sample observations and observed-region digests must not be described
as whole-file verification. The infrastructure validates supplied records and
coverage claims without parsing or verifying the raw inputs themselves.

Canonical manifest serialization is deterministic and strict: stable ordering
and content-derived identities, closed field/type/enum contracts, and rejection
of duplicate JSON keys, nonfinite values, inconsistent derived values, and invalid
references. Manifest loading validates the contract. Publication uses canonical
bytes, atomic replacement, and a manifest SHA-256; this small-artifact digest
does not establish raw-input content integrity.

M10.1 added no FASTQ/BAM parser, `pysam`/`samtools` dependency, public
raw-inspection tool, planner/compiler/registry/verifier/report integration,
alignment, liftOver, or cell-by-cCRE execution. Existing scientific execution
and planning contracts remain unchanged.

Accepted validation, including the contract-hardening pass:

| Acceptance suite | Result |
| --- | --- |
| M10.1 focused | 194 passed |
| Relevant regression | 75 passed |
| Full lightweight regression | 1702 passed, 54 skipped, 7 warnings |

### Milestone 10.2 — FASTQ data-layer vertical slice

M10.2 is complete and accepted, including the suffix/content and missing-role
hardening pass. `src/agent/tools/data/_raw_fastq.py` provides deterministic,
read-only FASTQ discovery and inspection through `inspect_fastq_inputs()`.
It produces the accepted M10.1 `RawIntakeManifest`: artifact
`agent.raw-scatac-intake`, schema version `1`, intake contract
`raw-scatac-intake.v1`, and route `fastq-to-cell-by-ccre.v1` remain unchanged.
FASTQ-specific facts use bounded canonical evidence under `raw-fastq.v1`.
This is a data-layer API, not a ToolRegistry/public Agent capability.

Agent inspection accepts `.fastq`, `.fastq.gz`, `.fq`, and `.fq.gz`; this does
not establish the naming conventions accepted by external Cell Ranger tools.
Selection supports explicit local regular files and non-recursive local
directories, with deterministic lexical discovery and bounded candidate/entry
counts. Remote URLs and recursive discovery are unsupported. Explicit file
symlinks resolve to canonical paths and duplicate canonical aliases collapse;
conflicting hard-link aliases and directory-discovered candidate symlinks are
rejected. Source directories are not mutated.

| Repository-owned inspection bound | Limit |
| --- | --- |
| Candidate files / selections | 128 each |
| Directory entries per directory | 16,384 |
| Records inspected per file | 256 |
| Decoded bytes per file | 2 MiB |
| Line size, including terminator | 16 KiB |
| Encoded gzip input | 4 MiB |

The reviewed filename grammar is
`[sample]_S[number][_L[lane]]_[role]_[chunk]` followed by an accepted suffix.
Roles are `R1`, `R2`, `R3`, `I1`, and `I2`; lanes and chunks have three digits.
Parsing proceeds from the right so sample tokens may contain underscores.
Missing lane remains missing. Grouping uses the canonical leaf location, sample
token, sample number, lane state/value, and chunk. Matching sample names across
independent roots are never merged. Filename grouping is syntactic evidence
only: it establishes neither biological sample/replicate/condition nor shared
barcode identity. Unrecognized names remain independent unresolved groups.

The first supported assay family is **10x / Cell Ranger ATAC-compatible**,
requiring explicit `FastqAssay.TENX_ATAC` authority before filename roles receive
a supported ATAC interpretation. Neither filenames nor read lengths establish
assay identity; generic R1/R2 paired-end input is not automatically 10x ATAC.

| Layout | Identity | Genomic read 1 | Raw cell-barcode / i5 read | Genomic read 2 | Optional sample index |
| --- | --- | --- | --- | --- | --- |
| A | `tenx-atac-r1-r2-r3.v1` | R1 | R2 | R3 | I1 |
| B | `tenx-atac-r1-i2-r2.v1` | R1 | I2 | R2 | I1 |

Supported assay/layout evidence permits `FASTQ_READ` barcode provenance with
locator `R2` for A or `I2` for B. I1 is never the cell-barcode source. No
corrected/canonical barcode identity is claimed, and barcode values are never
persisted. Group-local barcode identity scope remains M10.1-derived; identical
strings in independent groups do not establish the same cell.

A declared or uniquely determined candidate layout missing a required role
produces `FASTQ_REQUIRED_ROLE_MISSING`, with exact absent roles in canonical
evidence. Missing required input yields `NEEDS_USER_INPUT`, subject to other
findings and M10.1 precedence: an additional required artifact must be supplied,
without automatically declaring the experiment `INVALID`. Missing optional I1
is acceptable. Duplicate-role, incompatible-role, unresolved-layout, and
unresolved-assay findings remain distinct. No file is invented or repaired.

Caller guidance reserves optional `declared_layout` for incomplete, explicitly
declared 10x assay inputs that cannot otherwise distinguish A from B. It accepts
only the supported A/B identities, applies to all selected groups, and never
replaces deterministic filename/content inspection or assay authority. Without
such a declaration, R1/R2 preserves both conditional alternatives (A missing R3,
B missing I2), rather than guessing one. Evidence distinguishes declared-layout,
unique-candidate, and alternative-candidate bases. An unresolved assay or
unresolved grouping does not support a precise missing-role assertion.

The bounded parser checks four LF/CRLF-terminated FASTQ lines, an `@` header,
a `+` separator, equal sequence/quality lengths, and bounded printable ASCII
sequence/quality content without restricting sequence to A/C/G/T. Optional
identifier text on the separator must exactly repeat the header text after `@`.
Line/component and decoded-byte limits bound record allocation; limit stops
are distinguished from malformed/truncated records. This is a narrow parser
contract, not unrestricted support for every FASTQ representation.

Actual compression is determined from content/magic bytes, independently of the
filename suffix hint. Valid plain and gzip FASTQ are supported. A misleading
suffix produces advisory `FASTQ_COMPRESSION_SUFFIX_MISMATCH`; mismatch alone
does not downgrade readiness. Inputs are never renamed or recompressed. Gzip
corruption encountered during inspection is invalid, including trailer/CRC
errors encountered while reaching EOF. Malformed decoded FASTQ remains invalid.
Uninspected gzip tails are not certified; naming preparation for a future
external executable is not missing scientific information in M10.2.

Multi-read synchronization compares sampled first whitespace-delimited header
tokens after removing `@` and normalizing only terminal `/1` or `/2`. There is
no fuzzy matching, reordering, or resynchronization. Observed read-ID mismatch
is blocking/invalid. When all compared files reach EOF, unequal complete record
counts are blocking; an observed early EOF against another file's longer checked
prefix is also blocking. Budget termination is not reported as premature EOF,
and sampled agreement is not a claim of complete read-count equality.

Coverage explicitly distinguishes bounded samples from complete coverage;
complete requires sequential EOF observation under the parser contract. It
records inspected records/decoded bytes, declared limits, EOF, and stop reason.
The observed-region SHA-256 covers only inspected decoded content, including
observed partial components; it is not a whole-file hash. No read IDs, sequences,
qualities, or barcode vectors are persisted.

`observe_fastq_sources()` is the reusable low-level source-reinspection primitive.
It reopens recorded FASTQ inputs and reproduces bounded structural observations,
observed-region digests, and synchronization summaries without trusting
serialized readiness. Recorded size/mtime and before/after snapshot checks guard
against materially changing sources; inspection preserves source bytes/mtimes.
The primitive supports later independent orchestration verification and is not
yet connected to `verify_step()`. Operational selection/read/snapshot failures
use sanitized `RAW_FASTQ_*` errors; safely observed scientific defects remain
manifest findings, preserving other groups where inspection remains trustworthy.

Species is never inferred from FASTQ filenames or contents. Explicit human maps
to target `hg38`; explicit mouse maps to `mm10`, through M10.1. FASTQ source
coordinate assembly is not applicable. Alignment to the target reference is a
normal downstream prerequisite and does not itself downgrade readiness. No
liftOver or reference conversion occurs.

Accepted representative behavior below assumes other common M10.1 gates are
satisfied; human is declared where hg38 is shown, and species is deliberately
absent in the final row:

| FASTQ input | Readiness | Target | Barcode locator |
| --- | --- | --- | --- |
| Declared human Layout A | `READY` | hg38 | R2 |
| Declared mouse Layout B | `READY` | mm10 | I2 |
| Matching names without assay declaration | `NEEDS_USER_INPUT` | hg38 | Unknown |
| Generic R1/R2 | `NEEDS_USER_INPUT` | hg38 | Unknown |
| Declared supported layout missing required role | `NEEDS_USER_INPUT` | hg38 | Unknown |
| Malformed FASTQ | `INVALID` | hg38 | Unknown |
| Sampled read-ID mismatch | `INVALID` | hg38 | Unknown |
| Supported Layout A with unknown species | `NEEDS_USER_INPUT` | Unresolved | R2 |

M10.2 introduced no BAM support, `pysam`, `samtools`, alignment, realignment,
liftOver, barcode correction, fragments, cell calling, cell-by-cCRE construction,
ToolRegistry capability, `ArtifactSemanticKind` change, planner/compiler change,
orchestration verifier dispatch, or reporting integration.

Accepted validation, including contract hardening:

| Acceptance suite | Result |
| --- | --- |
| M10.2 focused | 177 passed |
| M10.1 regression | 194 passed |
| Relevant data/artifact regression | 75 passed |
| Full lightweight regression | 1879 passed, 54 skipped, 7 warnings |

### Milestone 10.3 — BAM data-layer vertical slice

M10.3 is complete and accepted. `src/agent/tools/data/_raw_bam.py` provides
deterministic, strictly read-only BAM intake through `inspect_bam_inputs()`.
It populates the existing M10.1 `RawIntakeManifest`: artifact
`agent.raw-scatac-intake`, schema version `1`, intake contract
`raw-scatac-intake.v1`, and route `bam-to-cell-by-ccre.v1` remain unchanged.
BAM-specific compact observations use `raw-bam.v1` evidence. M10.2 FASTQ
implementation and behavior remain unchanged. This is a data-layer API, not a
public ToolRegistry/Planner capability; readiness remains separate from execution
success and follows M10.1 deterministic derivation and precedence.

The tested optional backend is `pysam==0.24.1` (accepted environment: htslib
`1.24`), declared in `requirements/bam.txt`. It is lazy-loaded only on BAM
execution paths. Agent import, M10.1, M10.2 FASTQ inspection, and existing H5AD
workflows remain functional without pysam. A BAM attempt without it raises
sanitized `RAW_BAM_DEPENDENCY_UNAVAILABLE`; untested pysam versions are rejected
with `RAW_BAM_BACKEND_VERSION_UNSUPPORTED`. No external `samtools` executable
is required. Agent owns scientific interpretation; pysam/htslib owns BAM format
access, with no custom BAM binary decoder.

Selection accepts explicit local `.bam` files and non-recursive local
directories, ordered lexically and deterministically. One BAM forms one
independent raw-input group; filename similarity never merges BAMs. `.bai` and
`.csi` are sidecar observations only. Canonical duplicate aliases collapse;
conflicting hardlink aliases and directory-discovered candidate symlinks are
rejected. SAM, CRAM, remote URLs, and recursive discovery remain unsupported.
Production inspection never modifies source BAMs or source directories.

| Repository-owned inspection bound | Limit |
| --- | --- |
| Selections / candidate files | 128 each |
| Directory entries per directory | 16,384 |
| Sequential alignment records per BAM | 256 |
| Header projection | 1 MiB |
| Reference dictionary records | 4,096 |
| Read groups | 256 |
| Programs | 128 |
| Distinct normalized metadata values | 4 |

Lazy `pysam.AlignmentFile` opens BAM in binary read mode; deterministic prefix
inspection uses `fetch(until_eof=True)` without an index. A separate explicit
index probe avoids letting corrupt sidecars determine sequential readability.
Reaching EOF before the record bound may establish complete sequential coverage;
stopping at the bound remains sample-scoped, without certifying uninspected
tails. `decoded_bytes_inspected` and `decoded_byte_limit` are `None`. Header
limits apply after backend decoding. Neither the record bound nor the header
projection limits claim hard decoded-byte/pre-allocation memory bounds within
pysam/htslib. Normalized observation/source digests are compact summary identities,
not whole-file BAM hashes or hashes of read/barcode vectors.

Header evidence is restricted to reviewed compact facts. `@HD` presence,
version, and `SO` declaration are observed; absence of optional `@HD` alone is
not invalid. Ordered `@SQ` names/lengths and present `M5` reference-sequence
digests are compactly fingerprinted. Reviewed `AS` and `SP` fields contribute
metadata assertions. `@RG` supplies compact read-group/library/sample counts;
exactly one authoritative, consistent library identity may populate M10.1
library provenance. Multiple libraries are not collapsed; RG/SM never establish
experimental condition or replicate. `@PG` supplies narrow identity/version
provenance. Arbitrary reference `UR` fields and complete `@PG CL` command lines
are not persisted.

Species requires explicit declaration or complete reviewed authoritative SQ
evidence. Reviewed header aliases include Homo sapiens/human → `human` and
Mus musculus/mouse → `mouse`; no species inference uses BAM filenames, read
sequences, or chromosome naming. Assembly normalization supports GRCh38/hg38 →
`hg38` and GRCm38/mm10 → `mm10`; other accepted normalized source identifiers
remain distinct. Incomplete reviewed SQ assertions remain observations rather
than complete header authority, and contradictory assertions remain conflicts.
Neither species nor chromosome names establish exact source assembly.

Human target assembly remains `hg38`; mouse remains `mm10`. Source and target
are independent, with MATCH/MISMATCH/UNKNOWN/CONFLICT semantics owned by M10.1.
Human source hg38 and mouse source mm10 match their respective targets. Human
source hg19 mismatches target hg38 and requires harmonization, but route
admissibility remains unresolved; this is not automatically `READY_WITH_REPAIRS`.
Human with unknown source retains target hg38 and requires user input.
M10.3 detects mismatch without establishing that reads/cell identity can safely
be recovered, that a supported realignment route exists, or that preparation
is admissible. It implements no BAM coordinate liftOver. Transformation-route
decisions belong to future M11 work, not this accepted inspection slice.

Sort declaration and observed ordering remain separate. `@HD SO` is declared
metadata; sampled primary mapped records permit local coordinate comparisons.
Sampled consistency does not prove whole-file sorting. An observed inversion
preserves a local finding, including contradiction of a coordinate declaration.
Sort findings are currently advisory and do not automatically create preparation
requirements; sorting is deferred to later preprocessing routes.

Index observations distinguish absent, openable, unusable, and competing local
BAI/CSI candidates. No competing candidate is silently preferred. Sequential
inspection needs no index and creates none. An openable index does not prove
universal index correctness. Missing index alone is neither `INVALID` nor
automatically `READY_WITH_REPAIRS`; unusable/competing index findings are advisory.

Sampled record counts include primary, secondary, supplementary, mapped/unmapped,
paired/unpaired, read1/read2, proper-pair, duplicate, and QC-fail flags. No
biological QC thresholds are applied. Individual read names, sequences,
qualities, CIGAR vectors, and coordinates are not persisted.

| Standard tag | Accepted interpretation |
| --- | --- |
| `CB` | Usable sampled cell identifier → `BAM_CELL_IDENTIFIER`; generic CB is not universally corrected |
| `CR` | Raw cellular barcode sequence → `BAM_RAW_SEQUENCE` when usable CB is unavailable; future barcode processing remains a normal downstream prerequisite |
| `CY` | Raw cellular barcode-quality evidence associated with CR |
| `BC` / `QT` | Sample/library barcode and quality evidence, never cell identity |
| `RG` | Read-group provenance, never cell identity |

Usable CB takes precedence over CR while preserving CR/CY observations. Reviewed
tag types, nonempty values, and duplicate tags are checked without coercion.
Prevalence records explicit all-sampled, primary, and mapped-primary denominators
and present/usable/invalid counts. Zero observations mean not observed in the
inspected sample, not absent from the complete BAM. Barcode values are never
persisted, suffixes are not stripped, and no minimum-prevalence threshold is
invented. Generic tags retain general SAM semantics. Exact reviewed Cell Ranger
ATAC program provenance may establish ATAC assay and its specific corrected/
known-good CB, raw CR, and quality CY interpretation; these semantics are never
universalized to arbitrary CB. Generic aligner provenance alone does not establish
ATAC assay; otherwise an explicit supported assay declaration is required.

Group-local identity is normally sufficient for sampled CB. Independent BAM
groups never merge identical barcode values automatically. CR with demonstrably
multiple independent libraries leaves identity scope unresolved. An explicit
decorative namespace is not required when group-local scope is already safe.

`observe_bam_source()` independently reconstructs source observations, compact
header/reference identity, bounded record counts, tag prevalence, sort/index
observations, and the normalized observation digest without trusting serialized
readiness. Recorded size/mtime and before/after source/sidecar snapshot checks
reject material changes; source bytes/mtimes are preserved. This primitive is
intended for later independent orchestration verification and is not wired into
`verify_step()`. Operational dependency/access/stability failures raise sanitized
errors. Observed malformed/truncated content produces scientific `INVALID`
findings, preserving other valid groups where trustworthy inspection is possible.

Accepted representative outcomes assume other common gates are satisfied:

| BAM input | Readiness / scientific consequence |
| --- | --- |
| Human hg38 + CB | `READY`; target hg38, MATCH |
| Mouse mm10 + CB | `READY`; target mm10, MATCH |
| Human hg19 | `NEEDS_USER_INPUT`; target hg38, MISMATCH, harmonization admissibility unresolved |
| Human + unknown source | `NEEDS_USER_INPUT`; target hg38, source remains unknown |
| CB absent, CR present, safe group-local scope | `READY` with future barcode-processing prerequisite |
| BC/QT only | `NEEDS_USER_INPUT`; cell barcode source unknown |
| Missing index | Sequential inspection succeeds and may remain `READY` |
| Observed malformed/truncated BAM | `INVALID` |
| Multi-library CR ambiguity | `NEEDS_USER_INPUT`; identity scope unresolved |

M10.3 introduced no production BAM sorting, index creation, alignment,
realignment, FASTQ recovery, liftOver, barcode correction, whitelist processing,
fragment construction, cell calling, cell-by-cCRE, ToolRegistry/public
raw-inspection capability, `ArtifactSemanticKind` change, planner/compiler change,
orchestration verifier dispatch, or reporting integration. At the M10.3 checkpoint,
M10.4 and M11 remained future work.

Accepted validation used synthetic temporary BAM/index fixtures with pysam enabled:

| Acceptance suite | Result |
| --- | --- |
| M10.3 BAM focused | 121 passed |
| M10.1 manifest | 194 passed |
| M10.2 FASTQ | 177 passed |
| Relevant regression | 75 passed |
| Full lightweight regression | 2000 passed, 54 skipped, 7 warnings |

### Milestone 10.4 — Raw intake registry, Planner, and verification integration

M10.4 is complete and accepted. `inspect_raw_scATAC` is the only registered
high-level raw-sequencing intake capability, with planning role `INSPECTION` and
recovery identity `inspect-raw-scatac-v1`. Private FASTQ/BAM inspectors remain
internal helpers, not Planner tools. The public API in
`src/agent/tools/data/raw_scatac.py` is:

```python
inspect_raw_scATAC(
    raw_input_paths: Sequence[str | Path] | str | Path,
    output_dir: str | Path,
    *,
    species: str | None = None,
    raw_assay: str | None = None,
    source_genome_assembly: str | None = None,
    fastq_layout: str | None = None,
) -> RawScATACInspection
```

Inputs may be one local path or a JSON-frozen tuple/list of local paths,
including non-recursive directories. Bounded deterministic discovery dispatches
FASTQ-only selections to M10.2 and BAM-only selections to M10.3. Mixed selections
fail closed with `RAW_INPUT_KIND_MIXED`; empty/invalid selections produce stable
sanitized input errors. Dispatch does not run both parsers to guess a format.
FASTQ execution and verification do not import pysam; BAM retains its accepted
optional lazy dependency. There are no public arguments for input kind, barcode
read/tag, inspection budgets, target assembly, output filename, or overwrite.
Those details remain deterministic Agent concerns under the accepted contracts.

Declarations come from structured request inputs, not model-invented facts:

| Declaration | Accepted meaning |
| --- | --- |
| `species` | Explicit normalized lowercase declaration; other declared species can truthfully yield `UNSUPPORTED` |
| `raw_assay` | `TENX_ATAC` for FASTQ/BAM; `SCATAC` for BAM only |
| `source_genome_assembly` | Explicit source coordinates for BAM only; never inferred from species |
| `fastq_layout` | `tenx-atac-r1-r2-r3.v1` or `tenx-atac-r1-i2-r2.v1`, requiring FASTQ/TENX_ATAC context |

Incompatible declarations fail closed rather than supplying guessed assay or
coordinate authority. Human target remains hg38; mouse remains mm10. M10.1 owns
source/target compatibility, preparation admissibility, and readiness derivation.

Publication uses canonical M10.1 bytes and the deterministic filename
`raw-scatac-intake-<full-sha256>.json` inside managed `output_dir`, through the
accepted atomic publication helper. Strict reload confirms actual bytes/digest.
An identical existing artifact is reused idempotently; conflicting content is
preserved and rejected. No overwrite parameter, random ID, or publication-time
timestamp enters artifact identity. Recorded source mtimes remain source evidence.

The exact lightweight `RawScATACInspection` result fields are:

```text
status, manifest_path, manifest_sha256, artifact_type,
artifact_schema_version, intake_contract_version, input_kind, readiness,
n_files, n_groups, n_issues, n_required_information, n_repairs, n_prerequisites
```

`status="success"` means inspection execution succeeded, not that data are
scientifically `READY`. `input_kind` is `fastq` or `bam`. The authoritative
artifact remains `agent.raw-scatac-intake`, schema `1`, contract
`raw-scatac-intake.v1`. The full manifest is never embedded in the tool result.
The strict registry result contract checks exact fields, identities, digest shape,
readiness vocabulary, and bounded/coherent counts without reinspecting sources.

Planning adds `RAW_SCATAC_SEQUENCING = "raw_scatac_sequencing"` and
`RAW_SCATAC_INTAKE_MANIFEST = "raw_scatac_intake_manifest"`. Existing
`RAW_SCATAC` and `raw_scatac_dataset.v1` retain processed-H5AD/matrix semantics.
Authoritative consumer ports authorize these request sources:

| Consumer port | Request source |
| --- | --- |
| `raw_input` | `raw_input_paths` |
| `output_dir` | `output_dir` |
| `species` | `species` |
| `raw_assay` | `raw_assay` |
| `source_genome_assembly` | `source_genome_assembly` |
| `fastq_layout` | `fastq_layout` |

Existing H5AD `input_path` is not authorized for `raw_input`. Application-managed
`output_dir` is compiler-bound, never model-authored. The sole producer port is
`intake_manifest`, semantic type `raw_scatac_intake_manifest.v1`, with members
`manifest_path` and `manifest_sha256` only. Readiness, target assembly, barcode
source, input kind, and inferred species are not planner-composable output
members. No authorized semantic channel connects this manifest directly to
EpiZoo/H5AD consumers; future preprocessing must construct the required processed
cell-by-cCRE/H5AD input first.

Scripted wire-v4 acceptance used the request: "Inspect these raw mouse scATAC
FASTQs and tell me whether they are ready for preprocessing." The model selected
`inspect_raw_scATAC` and the semantic source `raw_input_paths`; the compiler bound
actual raw paths, managed output directory, explicit species/assay, and applicable
declarations from the request. Structured path values are absent from model
context. The natural-language prompt itself retains the existing pass-through
contract. The model does not author FASTQ/BAM kind, read roles, BAM tags, target
assembly, inspection budgets, or output paths. Unique authorized bindings need
no redundant model selections. Explicit wire-v3 compatibility remains accepted;
the historical M9 benchmark retains its processed-H5AD corpus.

`verify_step()` explicitly dispatches to
`src/agent/orchestration/raw_scatac_verifier.py`. Verification:

1. Validates resolved arguments and the normal registry result contract.
2. Requires the manifest to belong to resolved managed `output_dir`, with the
   expected content-addressed filename.
3. Strictly loads actual bytes and checks SHA-256, artifact/schema/contract identity.
4. Reconstructs current raw-source inspection through the accepted private
   M10.2/M10.3 implementations with the same resolved explicit declarations.
5. Compares canonical reconstructed/stored manifests and the actual byte digest.
6. Derives the lightweight summary from the verified manifest and requires exact
   agreement with the returned result.

This independently checks source inventory and observations; it never calls
public `inspect_raw_scATAC` or publishes another manifest. Tests detect source,
BAM-index observation, declaration, digest, content, and summary drift, including
self-consistent forged manifests and noncanonical bytes. Source checking retains
M10.2/M10.3 bounded coverage: it does not certify uninspected tails or turn BAM
summary digests into whole-file hashes.

A truthful `NEEDS_USER_INPUT`, `UNSUPPORTED`, or `INVALID` manifest can execute
successfully and pass verification. Verification establishes the authenticity
and source binding of the finding, not scientific readiness. In particular,
truthful `INVALID` means successful inspection with verified invalid-input
findings, not an automatic runtime exception.

PLAN_ONLY performs zero public raw-tool execution, zero private FASTQ/BAM
inspection, zero publication, and zero source reinspection. It requires no
pysam import and returns `PLANNED` with no step results. Subprocess acceptance
blocks pysam imports for Runtime/Application PLAN_ONLY and for FASTQ execution
plus verification. Application-managed output binding uses the existing workspace.

Verified FASTQ and BAM Runtime EXECUTE and durable completed-step persistence
are accepted. Terminal resume preserves immutable-return behavior, with no
planner rerun or fresh source check. Nonterminal resume revalidates completed
raw work and reuses its production result; pending work may execute normally.
Source drift at that fresh verification boundary blocks further production.
The two-step acceptance recorded one production call before interruption and
one additional call for the pending step after successful resume; the completed
step was not rerun. Content-addressed reuse produces no duplicate artifact.
Existing cooperative cancellation behavior remains unchanged.

Errors distinguish user/input failures, environment/dependency failures,
verification/source-integrity failures, and output/resource failures from
scientific readiness. Stable raw-intake/FASTQ/BAM codes and sanitized policy
messages are preserved. No automatic retries were introduced for deterministic
input/scientific failures. Adding the registry capability does not change
unrelated historical plan recovery identities.

M10.4 required no production changes to M10.1 manifest implementation, M10.2
FASTQ, M10.3 BAM, Runtime, Executor, RunStore, Application service, semantic
compiler, semantic prompt, semantic wire-v4, LLMPlanner, or evidence/report code.
Existing export/inventory test snapshots were updated for the added capability.
The accepted path is AgentRequest → planning → Runtime execution → independent
step verification → persistence. At the M10.4 checkpoint, full
`ResearchAgentApplication.run(EXECUTE)` raw-intake evidence/report composition
remained deferred to M10.5.

M10.4 introduced no alignment, sorting/index creation, realignment, FASTQ
recovery, liftOver, barcode correction, whitelist processing, fragment generation,
cell calling, TSS/FRiP/QC metrics, cell-by-cCRE, EpiZoo inference, evidence/report
integration, CLI convenience flags, or M11 preprocessing. At that checkpoint,
M10.5 and M11 remained unimplemented.

Accepted validation:

| Acceptance suite | Result |
| --- | --- |
| Public tool | 64 passed |
| Verifier | 27 passed |
| Semantic/v3/v4 | 12 passed |
| Lifecycle/no-pysam | 12 passed |
| M10.1 | 194 passed |
| M10.2 | 177 passed |
| M10.3 | 121 passed |
| Relevant orchestration regression | 1124 passed, 3 warnings |
| Full lightweight regression | 2115 passed, 54 skipped, 7 warnings |

### Milestone 10.5 — Raw intake evidence, report, and full Application integration

M10.5 is complete and accepted. The user-visible path is AgentRequest →
natural-language planning → `inspect_raw_scATAC` → source-aware verification →
AnalysisEvidence → no visualization → deterministic verified Markdown report →
successful `ResearchAgentApplication.run(EXECUTE)`. M10.5 adds no scientific or
planning capability beyond M10.4. M10 supplies intake/preflight; raw-data
preprocessing remains future work.

The existing `_ToolProjection` architecture explicitly supports
`inspect_raw_scATAC`, with exact recovery identity `inspect-raw-scatac-v1`.
Projection fails closed when the registry's required result-field set or recovery
identity differs from the accepted M10.4 contract. Lightweight result facts are:

```text
input_kind, readiness, n_files, n_groups, n_issues,
n_required_information, n_repairs, n_prerequisites, artifact_type,
artifact_schema_version, intake_contract_version
```

`status`, `manifest_path`, and `manifest_sha256` remain the other three registry
result fields. Execution status is not scientific readiness. The manifest path
is primarily an evidence artifact, not a scientific summary fact, and the full
manifest is never embedded in AnalysisEvidence.

The artifact projection uses result field `manifest_path`, kind
`raw_scatac_intake_manifest_json`, and authoritative digest field
`manifest_sha256`. Its verification basis records fresh raw-intake step
verification, strict manifest loading, authoritative manifest SHA-256, and
canonical source reconstruction with bounded reinspection. The digest protects
the small authoritative manifest artifact; it is not a whole-file FASTQ/BAM hash.

Before projecting each raw-intake step, evidence retains the existing fresh
`verify_step(...)` boundary, invoking the accepted M10.4 source-aware verifier.
After that passes, it strictly loads the manifest using the expected SHA-256
for derived facts. Stored verification, readiness, counts, or digests alone do
not authorize projection. Raw-source changes, applicable BAM index-observation
changes, declaration drift, manifest byte/digest drift, and forged result
summaries fail closed. Evidence never calls the public production
`inspect_raw_scATAC` tool and never publishes a second raw manifest; fresh private
source reconstruction is verification, not repeated production.

Derived summaries have deterministic ordering and aggregate repeated groups or
files rather than copying their records. Cardinality follows the bounded public
selection and accepted intake vocabularies:

| Evidence summary | Accepted content |
| --- | --- |
| Overall | Input kind, readiness, file/group counts, and issue/information/preparation/prerequisite counts |
| `group_readiness_counts` | All five states, including zero counts: READY, READY_WITH_REPAIRS, NEEDS_USER_INPUT, UNSUPPORTED, INVALID |
| `species_summary` | Resolution state, normalized resolved value where applicable, and count |
| `source_assembly_summary` | Resolved values, unknown, conflict, or not-applicable states and counts |
| `target_assembly_summary` | Target state/value counts; human → hg38 and mouse → mm10 when resolved |
| `assembly_compatibility_counts` | match, mismatch, source_unknown, source_conflict, target_unresolved, unsupported, not_applicable |
| `n_harmonization_required` | Number of groups requiring assembly harmonization; mismatch does not establish a supported repair route |
| `structure_counts` | M10.1 supported, unresolved, unsupported, and invalid structure counts |
| `barcode_source_counts` | Barcode provenance/source counts, without barcode values |
| `barcode_identity_scope_counts` | Group-local or unresolved identity-scope counts |
| `issue_codes` | Sorted unique structured issue codes; no repeated issue messages |
| `required_information_codes` | Sorted unique required-information codes |
| `preparation_summary` | Preparation code, admissibility state, and count |
| `prerequisite_codes` | Sorted unique normal downstream prerequisite codes |
| `coverage_summary` | Coverage-record scope/method counts, any-sample flag, sampled group/file counts, groups/files without inspection, and groups with insufficient usable coverage |

Species does not establish source assembly, and target assembly never substitutes
for source coordinates. FASTQ source coordinate assembly may be not applicable.
Required information, preparation/repair admissibility, and normal prerequisites
remain distinct. A normal prerequisite such as alignment is neither an error nor
evidence that processing has occurred. Barcode source alone does not establish
corrected/canonical identity; identical strings in independent groups do not
establish identical cells.

Coverage distinguishes complete sequential inspection reaching EOF from bounded,
sample-scoped inspection and absent/insufficient coverage where represented.
Sampled coverage never certifies uninspected tails or whole raw files. Even
complete sequential record coverage is not a cryptographic hash of raw-file bytes.

AnalysisEvidence remains `agent.analysis-evidence`, schema version `1`: M10.5
adds an explicit tool projection without changing the artifact shape. Canonical
publication, actual-byte verification, source-run identity binding, fresh step
verification, artifact digest checks, and unsupported-tool rejection remain in
the existing evidence architecture.

AnalysisReport now supports `inspect_raw_scATAC` through section
`raw_scatac_intake`, titled `Raw scATAC Intake`. Report schema and specification
remain version `1`. A local renderer in the existing report module consumes only
verified frozen evidence facts; scientific report claims use deterministic
wording, not LLM-generated prose. Every successful raw-intake report states that
inspection completed successfully and was independently verified, then states
preprocessing readiness separately:

| Readiness | User-facing interpretation |
| --- | --- |
| READY | Input satisfies the current preprocessing intake contract and may enter its intended route; preprocessing has not been performed |
| READY_WITH_REPAIRS | Supported preparation actions remain before preprocessing |
| NEEDS_USER_INPUT | Additional required information or input artifacts are needed |
| UNSUPPORTED | Observed input is outside the currently supported intake contract |
| INVALID | Inspection observed invalid or internally inconsistent raw input |

The report presents an intake overview, separate source/target/reference
compatibility, barcode identity/provenance, issue codes, missing information,
preparation requirements, normal prerequisites, inspection coverage, and manifest
artifact provenance. It labels groups as raw input groups, not biological groups.
Human hg19 BAM versus target hg38 is reported as a mismatch requiring
harmonization with unresolved admissibility, never as definitely safely
repairable or realignable. Manifest path and SHA-256 appear in the existing
provenance section rather than being repeated throughout the scientific summary.
Methods retain only input kind and intake contract identity.

Evidence/report output excludes sequencing reads, read names, barcode values,
quality strings, the full raw manifest, complete BAM reference dictionaries,
complete source command lines, and raw sequencing payloads. The manifest remains
the detailed authoritative intake artifact.

Raw-intake-only workflows expose no supported visualization kind. The
visualization artifact is absent and its workspace remains empty under existing
Application invariants; the figureless Markdown report is generated and verified
normally. No decorative or synthetic QC plots are produced.

Truthfully verified READY, NEEDS_USER_INPUT, UNSUPPORTED, and INVALID findings
all support Application status `SUCCEEDED`, with independent scientific
readiness. Operational/tool/verification/evidence/report failures still use the
normal Application error path. Representative synthetic acceptance used full
Application execution, with evidence present, no visualization, and a verified
report for every case below:

| Input | Accepted finding |
| --- | --- |
| Human FASTQ | READY; target hg38; source coordinates not applicable |
| Mouse FASTQ | READY; target mm10; source coordinates not applicable |
| FASTQ with species omitted | NEEDS_USER_INPUT; target unresolved; missing species listed |
| FASTQ with required role missing | NEEDS_USER_INPUT; stable `FASTQ_REQUIRED_ROLE_MISSING` finding preserved |
| Malformed FASTQ | INVALID; Application successfully reports the invalid-input finding |
| Human hg38 BAM | READY; source/target MATCH |
| Human hg19 BAM | NEEDS_USER_INPUT; target hg38, MISMATCH, harmonization required, admissibility unresolved |
| Human BAM with unknown source | NEEDS_USER_INPUT; source unresolved while target remains hg38 |
| Unsupported declared species | UNSUPPORTED; still truthfully reportable |

A synthetic route-assessed preparation fixture also demonstrated successful
Application composition with READY_WITH_REPAIRS. This is contract/presentation
acceptance, not introduction or validation of a production repair route.

Application resume preserves deterministic evidence/report artifacts, does not
rerun the planner or completed production raw inspection, and creates no duplicate
raw manifest. Fresh composition still revalidates sources; source drift can fail
evidence composition even when terminal Runtime resume returns its immutable
successful result. Full FASTQ Application composition passed with pysam imports
blocked. BAM acceptance used the optional `pysam==0.24.1` environment.

Tamper tests reject source drift, applicable BAM index-observation drift,
declaration drift, manifest modification/digest changes, forged raw summaries,
forged evidence aggregates, and changes between step verification and manifest
projection. Report verification reconstructs expected content from freshly
verified evidence and rejects modified readiness, assembly facts, requirement
codes, provenance paths/digests, and unexpected figure references, including
modified Markdown that has been externally rehashed. Evidence and report bytes
are deterministic for the same verified run under existing artifact conventions.

M10.5 production changes are limited to `src/agent/report/evidence.py` and
`src/agent/report/analysis_report.py`. No production change was needed to M10.1
manifest, M10.2 FASTQ, M10.3 BAM, M10.4 public raw tool, registry,
planner/compiler, verifier, Runtime, Executor, RunStore, Application service, or
visualization implementation. Existing processed-H5AD reporting remains unchanged.

M10.5 introduced no alignment, BAM sorting/index creation, realignment, FASTQ
recovery, liftOver, barcode correction, whitelist processing, fragments, cell
calling, TSS/FRiP/QC filtering, cell-by-cCRE, model inference, new planning
capability, visualization, CLI/UI, or M11 preprocessing. At that checkpoint,
M11 remained unimplemented.

Accepted validation:

| Acceptance suite | Result |
| --- | --- |
| Raw evidence | 24 passed |
| Raw report | 18 passed |
| Raw Application | 14 passed |
| Final combined raw report/Application | 32 passed |
| Existing evidence/report/application regression | 154 passed, 3 warnings |
| M10.1 | 194 passed |
| M10.2 | 177 passed |
| M10.3 | 121 passed |
| M10.4 raw-intake non-reporting | 115 passed |
| Relevant broader regression | 1208 passed, 3 warnings |
| Full lightweight regression | 2171 passed, 54 skipped, 7 warnings |

### M10.6 — Raw scATAC Intake & Preflight final acceptance and closeout

**Milestone 10 status: COMPLETE.** M10.6 accepts the full natural-language
request → semantic-v4 planning/compiler → raw intake → Runtime verification →
evidence → deterministic figureless report path. The starting accepted M10.5
checkpoint was `77177a4f25fe37e05ea91755cf89708b5cd4a16a`
(`Implement Milestone 10.5 raw intake reporting`): clean `main`, matching local
`origin/main`. Acceptance used the `agent` environment with Python `3.11.16`
and optional BAM backend `pysam==0.24.1`.

The code-level audit passed M10.1 contract/readiness, M10.2 bounded FASTQ,
M10.3 lazy pysam BAM, M10.4 planning/Runtime/verification, M10.5 evidence/report/
Application, and absence of M11 preprocessing. The authoritative artifact remains
`agent.raw-scatac-intake`, schema `1`, contract `raw-scatac-intake.v1`.
Source/target assemblies, barcode provenance/identity scope, required information,
preparation admissibility, normal prerequisites, and bounded coverage retain their
accepted distinctions. Execution success remains independent of readiness.

Canonical synthetic acceptance reused existing repository fixture helpers and
the scripted PlanningModel through the real semantic-v4/Application path, with
no handcrafted executable plan or live provider/network requirement:

| Full Application case | Accepted result |
| --- | --- |
| Human TENX_ATAC FASTQ, Layout A, synchronized R1/R2/R3 | SUCCEEDED; READY; source coordinates not applicable; target hg38; R2 raw barcode provenance; 256 of 300 records per file inspected with explicit sample coverage; alignment only a normal downstream prerequisite |
| Mouse SCATAC BAM, eight mapped primary records with usable CB | SUCCEEDED; READY; source mm10 / target mm10, MATCH; BAM cell identifier through CB; sequential EOF observed; no index required or created |
| Human SCATAC BAM, hg19 source, usable CB | SUCCEEDED; NEEDS_USER_INPUT; target hg38, MISMATCH; harmonization required with unresolved admissibility; report requires route/admissibility information and does not assert supported realignment, liftOver, or repair |

All three runs passed strict manifest loading and actual-byte SHA-256 checks,
fresh source-aware `verify_step()`, evidence verification, and report verification.
Evidence carries the authoritative manifest path/digest without copying the
manifest; the report references verified evidence and manifest provenance.
Visualization is absent, its workspace is empty, and no fabricated figure
references appear. Reports distinguish execution/verification from readiness and
do not describe sampled inspection as whole-file certification. Durable resume
returned identical results with one planning call and one production inspection
in total per run, without duplicate manifests.

Synthetic source bytes, SHA-256, sizes, modification times, and directory contents
were unchanged across execution, fresh verification, and resume. No BAM index or
other source-side artifact was created; all Agent outputs stayed in the managed
workspace. Full source hashes were acceptance-only immutability checks: production
observed-region digests do not certify whole raw-file contents. Narrow code audit
and durable-artifact scans confirmed exclusion of read names, sequences, qualities,
cellular barcode values, per-read BAM coordinates, full CIGAR vectors, arbitrary
`@PG CL`, and arbitrary reference UR paths. Synthetic inputs and demo artifacts
remained outside the repository.

Separate fresh-process FASTQ and BAM PLAN_ONLY acceptance blocked pysam imports
and guarded production calls, raw access, reinspection, and manifest publication.
Both returned PLANNED with only `inspect_raw_scATAC`, zero executed steps/results,
zero raw-access attempts, and no manifest, evidence, report, or visualization.
Durable planning state remains permitted; planning required no pysam import.

The observable model selection was only `inspect_raw_scATAC` and the `raw_input`
semantic source selecting `raw_input_paths`. Compiler binding supplied actual
paths, managed output directory, species, assay, and applicable source-assembly
declarations. Agent code retained format dispatch, layout/tag interpretation,
target assembly, inspection budgets, and manifest filename derivation. Literal
structured raw paths and private inspector names were absent from the planning
prompt/catalog/schema. Natural-language request text remains model-visible under
the existing contract; this acceptance did not use a live LLM.

One stale accepted-contract statement was corrected: the raw tool's registry
planning guidance still said reporting integration was deferred after M10.5.
Its replacement describes Application composition of verified evidence and a
figureless report while preserving the prohibition on direct manifest-to-EpiZoo
binding. This is the sole production correction, limited to guidance text; no
interface, compiler, Runtime, scientific algorithm, artifact schema, or dependency
changed. A regression in `tests/raw_intake/test_raw_intake_semantics.py` failed
before the correction and passed afterward for both actual prompt and catalog.
No new milestone integration file was necessary: existing raw reporting
Application tests cover FASTQ/BAM, truthful non-ready results, artifact composition,
and resume; existing lifecycle/subprocess tests cover PLAN_ONLY and blocked pysam.

Final acceptance used `PYTHONDONTWRITEBYTECODE=1`,
`NUMBA_CACHE_DIR=/tmp/agent-numba-cache`,
`MPLCONFIGDIR=/tmp/agent-matplotlib-cache`, and `PYTHONPATH=src` with
`conda run -n agent python -m pytest -q`:

| Acceptance suite | Result |
| --- | --- |
| M10.1 manifest | 194 passed |
| M10.2 FASTQ | 177 passed |
| M10.3 BAM | 121 passed |
| M10.4 raw-intake integration, excluding reporting | 116 passed |
| M10.5 raw-intake reporting/Application | 56 passed |
| Orchestration, providers, benchmarks, report, application, integration | 1246 passed, 3 skipped, 3 warnings |
| Full lightweight regression | 2172 passed, 54 skipped, 7 warnings |

M10 ends at intake/preflight. Raw preprocessing execution remains unimplemented:
alignment, realignment, BAM sorting/index creation or FASTQ recovery, liftOver, barcode/
whitelist correction, fragment generation, duplicate removal, cell calling,
TSS/FRiP/QC filtering, peak/cCRE overlap, cell-by-cCRE construction, raw-derived
H5AD, and model inference from FASTQ/BAM. Observing flags, mapping counts, tags,
or index presence does not perform those transformations. No GPU, checkpoint,
external samtools, internet, or external biological raw dataset was needed for
this acceptance.

### Milestone 11.1 — Preprocessing contracts and joint closeout

**M11.1 status: COMPLETE.** M11.1 establishes immutable contracts and identities
before raw preprocessing execution. M11.1a and M11.1b were jointly reviewed in
M11.1c from base `a440250055a41a5c76694ce6f1bb5c44560ef90c`
(`Complete Milestone 10 raw intake acceptance`). Joint review found no concrete
correctness defect; the accepted implementations and focused tests were retained.

The intended future execution boundary is:

```text
freshly verified RawIntakeManifest
    + ScATACReferenceBundle
    + LibraryProcessingContext
    → future prepare_scATAC_fragments
```

This is an architectural boundary, not an implemented preprocessing tool.
M10 owns bounded file/group, input-kind, structure/layout, species/source-assembly,
barcode source/locator, grouping/library-evidence, and intake-readiness facts.
M11.1b projects these facts through exact M10 binding checks and adds explicit
processing decisions; it does not introduce another FASTQ layout table or BAM
producer interpretation rule. M10 readiness does not establish complete
preprocessing policy or execution success.

#### M11.1a — ScATACReferenceBundle.v1

`src/agent/tools/data/scatac_reference.py` defines the frozen reference records:

```text
artifact_type    = agent.scatac-reference-bundle
schema_version   = 1
contract_version = scatac-reference-bundle.v1
```

V1 accepts only explicitly declared `human/hg38` and `mouse/mm10` pairs.
The bundle contains FASTA and FAI paths/content SHA-256s, contig count and ordered
contig identity, full cCRE BED path/content SHA-256, feature count and ordered
feature identity, coordinate/name conventions, optional annotation identity,
historical provenance, and `reference_identity_sha256`. It contains no M10 input
binding, chemistry, whitelist, barcode namespace, aligner index, or EpiZoo
filter/frequency resources. Optional annotation bytes are hashed; the declared
`unknown`, `gtf`, `gff3`, or `bed3` format is not biologically interpreted.

Construction hashes the complete plain FASTA, parses its supplied five-column
FAI, and streams the supplied BED3+ in original row order. FAI names must be
unique, lengths and line sizes positive, line width at least line bases, and
sequence offsets positive and within the FASTA file. FAI dictionary order is
its row order, even when different from sequence-offset order. No sequence scan
is performed to derive lengths when the FAI supplies the dictionary.

BED coordinates use `zero-based-half-open`; feature names use
`chrom:start-end.v1`. Every interval must satisfy
`0 <= start < end <= exact_FAI_contig_length`, and the chromosome must exist in
that dictionary. Coordinates/FAI integers are canonical unsigned decimal within
signed-int64 bounds: no signs, leading zeros except zero itself, or whitespace.
Chromosome text is preserved; empty names, colon/whitespace/control characters,
unknown contigs, duplicate canonical features, headers, and blank records fail.
Files are plain UTF-8 with tab-separated fields; CR/NUL and records exceeding
64 KiB fail. Extra BED columns are ignored for feature identity but remain
covered by the exact BED byte hash. There is no sorting, deduplication, alias
normalization, clipping, interval merging, or malformed-input repair.

`src/agent/tools/data/_ordered_identity.py` defines `sha256-utf8-lf.v1`:
SHA-256 over each exact UTF-8 record followed by LF, including the final record,
without a domain prefix, sorting, stripping, or Unicode normalization. A cCRE
record is `chrom:start-end`; a contig record is `name<TAB>length`. Empty collections,
empty records, duplicates, CR/LF in records, and invalid Unicode fail. The
enclosing schema/field supplies the semantic domain. BED/FAI row order is explicit;
a changed biological order changes its ordered digest. Duplicate detection uses
memory proportional to the number of unique records; no matrix is densified.

The module-level APIs are `build_scatac_reference_bundle`,
`validate_scatac_reference_bundle`, `canonical_reference_bundle_bytes`,
`load_scatac_reference_bundle`, `publish_scatac_reference_bundle`, and
`reinspect_scatac_reference_bundle_sources`. Build/reinspection read scientific
resources, with before/after file snapshots and exact byte/order identities.
Validate/load are lightweight and do not stat/open declared resource paths.
The manifest is bounded to 64 KiB. Errors use `ScATACReferenceError` and stable
`REFERENCE_*` codes. The builder supports expected feature count and ordered
digest checks; tiny fixtures are legal, so schema validity alone does not certify
an arbitrary BED as the project's canonical full vocabulary.

#### Accepted full reference instances

The read-only M11.1a acceptance probes reproduced the M11.0 BED and ordered-feature
identities below. Both species passed mandatory BED/FAI coordinate compatibility.
These are acceptance identities, not hard-coded production constants or path
defaults. Source files were not copied, reordered, regenerated, or modified.

| Instance | Full cCREs | FAI contigs | Existing downstream EpiZoo retained cCREs |
| --- | ---: | ---: | ---: |
| human / hg38 | 1,355,445 | 455 | 700,460 |
| mouse / mm10 | 1,341,077 | 66 | 814,020 |

```text
Human BED SHA-256:
bacbe420a7ceba9e9a529d72788ac6fa0a195e8bc86804d8fed51963369ee782
Human ordered feature SHA-256:
3d04a9b92096d3ee8fc2bd533d56744647c096a35211a53c662955704c737a60
Human FASTA SHA-256:
5be01555d98347fdb3714dc84c6f77c9d8bc774adcf32c6f7a8fa06f5baf5e51
Human FAI SHA-256:
3b425de206296a5c8053023fa5ca61da43cfe78c1737c12e58c83367c7e83c21
Human ordered contig SHA-256:
d06fcd768c9451398eb8e37d486c94e464efc5aca4991af4b05a423dcce3cd6f
Human reference_identity_sha256:
763015ed6557b6f7a82202b047190f750fe224a66b1ebc27626e3916d6ac1085

Mouse BED SHA-256:
6094091b2767c6e0fc57ca1af19a96dc4ddb30ace8ed6291dcc5b0496a0875a5
Mouse ordered feature SHA-256:
e2585fa28673779877fb3540d23ab6f36d929a11c901545e2459226dfa6b9fac
Mouse FASTA SHA-256:
db16cb4633191754f1d9cc70e73d2a1f60d03fdf62bcf4902a31a4717a3d2de7
Mouse FAI SHA-256:
c08b7b0365da58adcd63373d67de08ac34707eaabad322951bf78ab8b8895927
Mouse ordered contig SHA-256:
dc112a6f0b63e7fddb4b864cbf456aa98276c98df3341a29982b9cd8b200798d
Mouse reference_identity_sha256:
bf698c7842fd86043840e80e0744345bcb11b6a979d917d33c73305e9d23f179
```

The recovered mouse vocabulary has established local identity/compatibility;
its original historical source/accession remains unknown. Research-directory
and filename tokens do not establish biological provenance or production paths.

#### M11.1b — LibraryProcessingContext.v1

`src/agent/tools/data/scatac_library_context.py` defines:

```text
artifact_type    = agent.scatac-library-processing-context
schema_version   = 1
contract_version = scatac-library-processing-context.v1
```

The frozen context binds one exact M10 artifact path, manifest SHA-256, and
artifact/schema/contract versions to processing-library records. Each contains
an explicit namespace, selected group/source/locator bindings, input kind,
optional authoritative M10 source library ID, membership basis, explicit barcode
interpretation/correction policy, optional whitelist identity, and optional
caller-declared barcode length. Namespace and interpretation bases are
`caller_declaration`. There are no FASTA, FAI, assembly, cCRE, reference-bundle,
or model-resource fields. Reusing the generic `ResourceIdentity` and
`SourceProvenance` records from the reference module adds no reference binding.

`single_group` membership requires exactly one group. Multiple groups require
either `intake_library_id` (all carry the same authoritative M10 library ID) or
`caller_shared_library` (an explicit caller mapping). Conflicting authoritative
library IDs always fail. One library cannot mix FASTQ/BAM kinds. Source/locator
and source-library-ID projections must agree exactly with M10; unresolved
read-set structure/grouping, barcode source, or within-group barcode identity
scope fails. M10's other readiness dimensions remain future execution gates.

Each selected group belongs to exactly one processing library. Duplicate,
nonexistent, foreign-manifest, or multiply assigned groups fail. Selected groups
from a known shared M10 library cannot span independent namespaces.
`all_groups` requires complete selection; `explicit_subset` requires a proper
subset and permits explicitly omitted lanes. Membership is an unordered set:
group bindings sort by group ID and libraries sort by namespace. Namespace labels
must be unique and match `[A-Za-z0-9][A-Za-z0-9_.-]{0,127}`. No namespace is inferred
from filename syntax, group hashes, or sampled barcode values. Cell identity is
the semantic pair `(namespace, barcode_identifier)`; final reversible string
encoding is deferred. Group identity, processing-library membership, namespace,
cell identity, reference identity, and manifest byte identity are distinct.

FASTQ source/locator authority remains the M10 declared TENX_ATAC layout contract.
M11.1b copies the established bindings, with optional explicit caller assertions
checked for exact agreement. BAM `CB`/`CR` presence or generic producer evidence
does not automatically establish correctedness. Both raw and corrected BAM
interpretations require an explicit caller decision; no chemistry is inferred
from species, filenames, sampled read length, or reference selection.

The complete legal correction-policy table is:

| Input kind | Interpretation | Correction policy | Whitelist |
| --- | --- | --- | --- |
| FASTQ | `raw_sequence` | `whitelist_required` | Required |
| BAM | `corrected_identifier` | `already_corrected` | Absent |
| BAM | `raw_sequence` | `unqualified_raw_bam` | Optional |

There is no `AUTO` or missing-whitelist fallback to no correction. Raw BAM is
representable but has no qualified executable correction route. No valid context
asserts backend readiness. An authoritative declared barcode length must match
the whitelist's exact length when both are present. Bounded M10 length samples
do not silently become a chemistry specification.

#### Barcode whitelist identity and resource boundary

`BarcodeWhitelistIdentity` records an external resource path, exact file SHA-256,
historical provenance, entry count, uniform barcode length, candidate-set digest,
`syntax=uppercase-acgt-uniform.v1`, and
`set_identity_algorithm=sha256-ascii-sorted-lf.v1`. V1 accepts plain ASCII uppercase
`A/C/G/T`, one token of 1–256 bases per line, using LF separators and an optional
final LF. Empty files/records, duplicates, inconsistent lengths, spaces, CR,
suffixes, non-ASCII bytes, and other alphabets fail. There is no trimming,
uppercasing, suffix removal, reverse complement, or correction execution.

Exact file SHA-256 covers every byte. Candidate-set SHA-256 covers the tokens
sorted lexically as ASCII bytes, each followed by LF, with no domain prefix.
Only this candidate-set computation sorts whitelist tokens. Its schema field,
syntax and algorithm discriminator establish the domain; joint review found no
identity-domain ambiguity requiring a change. Reordering changes the file hash
and context identity even when the candidate-set digest stays equal. This does
not claim that a future backend is insensitive to physical file order.

The module-level APIs are `inspect_barcode_whitelist`,
`build_scatac_library_processing_context`,
`validate_scatac_library_processing_context`,
`validate_library_context_intake_binding`,
`canonical_library_processing_context_bytes`,
`load_scatac_library_processing_context`,
`publish_scatac_library_processing_context`, and `reinspect_barcode_resources`.
Build requires an expected intake SHA-256, reads M10 JSON, verifies all selected
projections, and freshly reinspects supplied whitelist identities. Explicit M10
binding validation reads only M10 JSON; explicit barcode-resource reinspection
recomputes whitelist byte/set identities. Context validation/load reads no M10
artifact or scientific source. Context JSON is bounded to 4 MiB, with at most
4,096 selected groups. Errors use `LibraryContextError` and stable `LIBRARY_*`
codes. These boundaries do not freshly verify FASTQ/BAM; future execution must
use M10's source-aware verification separately.

#### Shared serialization, provenance, publication, and package boundaries

Both artifacts use strict closed shapes, required fields, validated versions,
lowercase SHA-256 values, and rejection of duplicate JSON keys and nonfinite
numbers. Canonical bytes are UTF-8 JSON with sorted object keys, compact
separators, `ensure_ascii=False`, `allow_nan=False`, and no final newline.
Loaders can accept noncanonical formatting, but an expected manifest SHA-256
always protects the exact loaded bytes. A self-consistent manifest is not proof
of source authenticity; source verification is a separate operation.

Portable reference identity hashes the canonical bundle after excluding its
own digest and every resource path/provenance, prefixed by ASCII
`agent.scatac-reference-identity.v1` and one NUL. Portable context identity uses
ASCII `agent.scatac-library-processing-context.v1` and one NUL, excluding its own
digest, intake manifest path, and whitelist resource paths/provenance. It retains
the exact intake manifest SHA-256, membership/namespace/interpretation decisions,
and exact whitelist identities. Neither artifact incorporates the other's
identity. Manifest byte hashes additionally protect locations and historical
claims; relocating the same intake JSON is distinct from changing its contents.

`SourceProvenance` defaults to `basis=unknown` and null source/accession/citation.
Historical claims require `basis=caller_supplied` and at least one explicit
claim. Unknown history remains valid; path/filename tokens never create claims.
Hashes do not authenticate historical provenance, FASTA biological assembly,
FASTA/FAI sequence-level correspondence, whitelist chemistry suitability,
barcode biological correctness, cell-calling quality, or preprocessing success.
Assembly binding is explicitly caller-declared and the supplied FAI is the
dictionary authority, with no claim of independent sequence authentication.

Publication uses sibling temporary files in an existing caller-owned directory,
write/flush/fsync, strict staging validation, atomic no-clobber linking for
`overwrite=False` or replacement for explicit overwrite, directory fsync, and
final artifact validation. Concurrent publication conflicts, including identical
bytes, fail with an output-conflict error. Declared resource paths and existing
hardlink aliases are protected. Library-context publication additionally reads
and verifies the bound M10 JSON to protect its raw input paths; it does not read
raw contents or whitelist contents. Reference publication does not reinspect
sources. Both assume trusted local filesystems, not hostile path races; a
directory-fsync failure after publication may leave a complete artifact.

Package review retained `src/agent/tools/data/__init__.py` unchanged. Its exports
and neighboring tool packages expose execution tools/results; M10 manifest-domain
APIs already use direct module imports. M11.1 follows that convention, keeping
`_ordered_identity` internal and adding no Planner-visible ToolSpecs, registry,
compiler, Runtime, Application, evidence, or reporting integration.

#### M11.1 matrix proposal — explicitly superseded by M11.5a

Human and mouse use one species-independent fragment-overlap counting algorithm,
parameterized by the species-specific full reference bundle. For selected cell
`c` and canonical cCRE `j`:

```text
X[c,j] = sum of fragment contributions from cell c overlapping cCRE j
```

The original M11.1 proposal used the read-support/count field when present,
otherwise one per overlap. **M11.5a intentionally supersedes that weighting.**
Support in current fragments v2 has different producer-specific meanings across
FASTQ, BAM and external adoption; it cannot establish one universal biological
weight. The accepted `canonical-fragment-record-overlap-counts.v1` profile instead
adds exactly one per canonical record per distinct positively overlapping cCRE.
Support and strand do not affect overlap/value. No new deduplication, support
expansion, Tn5 shift, center/endpoint projection or fractional weighting occurs.
Counts sum without binarization. Exact selection rows and full reference columns,
including zero rows/columns and empty selection, remain authoritative.

Producer neutrality means equal admitted record geometry/multiplicity, selection
and reference yield equal logical matrices despite producer/support differences.
It does not equate upstream scientific policies or claim unique molecules,
sequencing completeness or universal historical training-matrix equivalence.
EpiZoo filtering, frequencies, TF-IDF, ranking, tokenization and inference remain
downstream. M11.5a introduces only internal contracts, reference provisioning and
bounded BEDTools qualification, not a registered matrix tool. See
[the M11.5a contract](docs/history/m11.5a-matrix-contract.md).

Project authority now accepts the full ordered feature vocabulary of
`/home/likeyi/program/EpiZoo/data/Fang2021_downsampled_2000_cells.h5ad` as the exact
mouse/mm10 reference vocabulary (1,341,077 features). Deterministic strict
`chrom:start-end` parsing provisions an ordinary reference BED with an explicit
hash-bound derivation receipt. This is not rediscovery of a historical BED or a
second mouse matrix path. The source SHA, derived identities and qualification
record are in the M11.5a document. Human and mouse both consume the existing
`scatac-reference-bundle.v1` interface.

#### Joint closeout acceptance and deferred execution

M11.1c self-review answers: (1) reference identity can change independently of
library-context identity; (2) library/whitelist/namespace decisions can change
independently of reference identity; (3) the future executor can consume both and
check lineage/reference compatibility, with that execution/preflight still to be
implemented; (4) filenames cannot authorize library merging; (5) group hashes do
not automatically become namespaces; (6) the FASTQ correction contract cannot
omit an explicit whitelist identity; (7) generic BAM CB cannot establish
correctedness automatically; (8) ordinary manifest loading reads no scientific
sources; (9) no alignment/fragments/QC/matrix execution was introduced; and
(10) human/mouse are two reference instances of one future counting architecture.

Committed tests use tiny temporary synthetic resources. M11.1a's read-only full
reference probes above are previously accepted resource evidence; M11.1b/c do
not require biological FASTQ/BAM or real-chemistry acceptance. Closeout validation
uses the `agent` environment, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH=src`,
`NUMBA_CACHE_DIR=/tmp/agent-numba-cache`, and
`MPLCONFIGDIR=/tmp/agent-matplotlib-cache`, with expensive model gates disabled.
Fresh M11.1c validation reproduced the accepted baselines:

| Acceptance suite | Result |
| --- | --- |
| M11.1a reference/ordered identity focused | 136 passed |
| M11.1b library/barcode context focused | 142 passed |
| Existing M10/data and M8 pseudobulk artifacts, excluding the two M11 focused files | 709 passed |
| Full lightweight regression | 2450 passed, 54 skipped, 7 warnings |
| `git diff --check` | Passed |

Focused suites are `tests/tools/data/test_scatac_reference.py` and
`tests/tools/data/test_scatac_library_context.py`. Relevant regression runs
`tests/tools/data`, `tests/raw_intake`, and
`tests/tools/analysis/test_replicate_pseudobulk.py`, excluding those two focused
files. Full regression uses `python -m pytest -q` under the environment above.
No dedicated README/AGENTS contract-test suite exists. The reviewed closeout
diff contains the five accepted implementation/test additions and README/AGENTS
documentation only: no biological datasets, checkpoints, generated artifacts,
production research-path defaults, dependency changes, or M11.2 execution.

At the M11.1 checkpoint, M11.2+ remained unimplemented: FASTQ backend qualification and alignment, actual
barcode extraction/orientation/correction behavior, chemistry-specific whitelist
suitability, aligner-index identity, canonical fragments and final reversible
cell-ID rendering, Tn5/dedup semantics, BAM backend/correction qualification,
cell calling, TSS/FRiP/QC, sparse cCRE matrix construction, raw-derived H5AD, and
new Planner-visible preprocessing tools. Backend availability alone is not a
contract defect. M11.1 adds no dependencies or executable wrappers and does not
claim Chromap, Samtools, Sinto, or SnapATAC2 preprocessing support. PLAN_ONLY
continues to execute zero scientific tools, inspect no biological inputs, and
produce no scientific preprocessing artifacts; existing managed-workspace and
durable planning-state persistence remain permitted. M11.2 requires a separate
scope and qualification before execution work begins.

## Milestone 11.2 — FASTQ to canonical fragments and joint closeout

**Milestone 11.2 status: COMPLETE.** M11.2b/c/d/e establishes verified FASTQ →
canonical fragments → freshly verified evidence → deterministic figureless report
through `ResearchAgentApplication`. M11.1 remains the independent reference and
library/barcode domain layer. The combined implementation is based on
`78941712bb6011f7140176cea8939fe4b7b30f46`; it does not change M11.1 history.
The public registry adds only `prepare_scATAC_fragments`. This section supersedes
historical statements that FASTQ alignment and fragments remain unimplemented.

### Qualified backend and scientific semantics

Chromap upstream is tag `v0.3.2`, commit
`5bd17e1f1c50805e76904efd021603cb6a1b6e23` (version output `0.3.2-r518`). Stock
paired barcode BED support saturates at 255. The accepted support-preserving patch
SHA-256 is `8d862e77d59213aa19b3fbc5f6014585a4b5f414f3e29143b68513ffd961df33`;
backend policy is `chromap-atac-agent-support-v1`. The qualified executable SHA-256
is `7ba402d0d69d08fedd525a4de83a4dd749670e88d4de507c236b07f03a285649`.
Source archive, compiler, build, executable and linked-runtime identities are
recorded in [qualification-build.json](third_party/patches/chromap/qualification-build.json).
The unchanged version string alone cannot qualify a binary. No stock fallback,
PATH lookup, automatic installation, or unqualified replacement is supported.

The patch widens the accepted paired barcode record's support and both in-memory
and low-memory duplicate accumulators to checked uint64, preserving final-group
handling and native temporary-record width. Other record types keep stock behavior.
It changes no mapping, duplicate key, representative selection, barcode correction,
MAPQ calculation, trimming or Tn5 algorithm. Support is the exact number of
Chromap-generated paired mappings assigned to the accepted cell-level duplicate
group, including the representative. The key uses corrected barcode, contig,
fragment start and length, without strand. Filtering uses the representative's
MAPQ; support can include lower-MAPQ mappings. It is neither a molecule count nor
a count of individually MAPQ-passing reads nor a canonical fragment-record count.

The fixed profile uses one thread, paired ATAC BED, cell-level deduplication,
whole forward barcode reads, and a verified whitelist of 1..32 bases. M11.1's
broader whitelist resource length range does not establish backend compatibility.
Chromap performs the sole Tn5 shift: start +4, end -5. Agent applies no second
shift and never clips or repairs coordinates. Optional upstream summaries remain
disabled; no FRiP/FRIC or cell-calling fact is derived from them. All shared-library
lanes execute together once; independent processing namespaces execute separately.
No library or chemistry identity is guessed from filenames.

### Reference index and runtime resources

`agent.chromap-reference-index`, schema 1, `chromap-reference-index.v1` is a
backend-specific derived resource, independent of the reference bundle. It binds
the exact reference manifest, portable reference identity, FASTA/FAI/ordered
contigs, qualified backend, k=17/w=7 build policy, actual index hash and size,
and its own content identity. Preparation verifies FASTA/FAI consistency and
publishes atomically; no aliasing or sequence rewriting occurs. Full index byte
reproducibility is not inferred from tiny rebuild tests.

New registered execution requires explicit `AGENT_CHROMAP_BIN` and absolute
`AGENT_CHROMAP_INDEX_ROOT`. The latter is a bounded catalog of at most 4096
immediate child index directories with valid manifests. Exactly one candidate
must match reference identity, qualified backend and build policy; zero/multiple
matches or malformed entries fail closed. Exact reference-manifest binding and
index content are reverified. No recursive search or automatic rebuild occurs.
The fixed packaging profile uses qualified `/usr/bin/sort`, `/usr/bin/bgzip`,
and `/usr/bin/tabix` identities in `_fragments_toolchain.json`. Executables,
indexes, flags, thread counts and overwrite/retry policy are not request science.
Registry construction and PLAN_ONLY do not resolve these resources.

### Canonical fragments and verification

`agent.scatac-fragments`, schema 1, `scatac-fragments.v1` binds exact intake,
library context, reference and index lineage. Compatible targets are human/hg38
and mouse/mm10. FASTQ only is implemented. Before execution, selected genomic
mate and barcode streams are fully synchronized to clean EOF, with exact
normalized record-name/order and count agreement, bounded per-record storage,
and decoded-stream digests. Optional I1 remains intake/source-snapshot provenance,
not an aligned barcode stream. Source snapshots and M10 bounded reinspection do
not establish immutable whole encoded FASTQ hashes against hostile race/rollback.

Canonical UTF-8 record-stream identity is SHA-256 of the exact ordered bytes:

```text
chrom<TAB>start<TAB>end<TAB>corrected_barcode<TAB>support<LF>
```

Coordinates are 0-based half-open and valid within exact FAI contigs. Sort order
is FAI rank, numeric start, numeric end, ASCII barcode. Repeated canonical keys
fail. Individual support is 1..2**64-1; aggregate support/counts are checked
through 2**128-1 without floating conversion. Namespace is a library-manifest
field; identity remains `(namespace, barcode)`. No combined rendered cell-ID
format or called-cell assignment is introduced.

Each library publishes BGZF plus TBI. The qualified profile is bgzip level 6,
one thread, tabix BED/TBI, GNU sort one thread/64M buffer and `LC_ALL=C`.
TBI's 2**29 coordinate boundary is enforced. Temporary sorting uses managed
staging. Detailed policies, manifests and non-guarantees are in
[the data-layer contract](docs/history/m11.2c-fragments.md).

The independent verifier rechecks intake/context/reference/whitelist/index
resources and recorded backend identity without realignment. It hashes full
BGZF and TBI bytes, independently decodes all BGZF blocks with CRC/ISIZE/EOF
checks, streams canonical records, validates coordinates/order/uniqueness,
whitelist membership and exact stream digest/counts/sum/max/distinct barcodes.
It checks tabix contig inventory, complete represented-contig queries and a
deterministic narrow overlap query per represented contig. It does not prove
alignment biology, rerun correction/deduplication, or repeat the full FASTQ scan.
Memory includes supplied whitelist candidates and observed distinct barcodes;
it does not retain full read or fragment-row arrays.

### Public tool, planning and durable lifecycle

```python
prepare_scATAC_fragments(
    intake_manifest_path, intake_manifest_sha256,
    library_context_path, library_context_sha256,
    reference_bundle_path, reference_bundle_sha256,
    output_dir,
)
```

All arguments are required. The lightweight result has exactly status,
manifest_path, manifest_sha256, artifact_type, artifact_schema_version,
contract_version, species, assembly, n_libraries, n_fragment_records,
and total_support. Strict result validation performs no scientific IO.

Reviewed consumer ports are grouped `intake`, `library_context`, `reference`,
and managed `output_dir`. Intake accepts an explicit existing request artifact
or `inspect_raw_scATAC`'s `raw_scatac_intake_manifest.v1`; context/reference are
request-only. Selecting a path selector mechanically binds its paired SHA.
The sole producer port `fragments` is `scatac_fragments.v1`, manifest_path/hash.
The LLM chooses scientific tools and sources. The unchanged generic semantic
compiler builds exact arguments, StepOutputRefs and dependencies. No inspection
is auto-inserted, and backend mechanics never enter the model-authored plan.
Explicit v3 remains compatible; combined prompt/schema remains 30,866 bytes
against the unchanged 31,000-byte ceiling. M11.2e adds no planning semantics.

Recovery policy is `prepare-scatac-fragments-fastq-v1`; no automatic same-step
retry is allowed. Specific sanitized errors distinguish data, verification,
environment, execution and resource failures; storage problems require external
correction. No arguments or scientific policy are silently changed.

A deterministic publication envelope binds run ID, full plan fingerprint, step,
tool, recovery policy and exact resolved arguments. The wrapper verifies the
fragments, writes a strict manifest-SHA receipt, fsyncs and atomically publishes
that envelope. A stale RUNNING step can recover only its exact intended receipt,
freshly verify it and reconstruct/checkpoint the result without another alignment.
No broad artifact scan or ordinary existing-output reuse is permitted. Missing,
conflicting, corrupt or wrong-policy receipts retain manual reconciliation.
A failed recovery checkpoint leaves the outcome recoverable on a later resume.
See [the orchestration contract](docs/history/m11.2d-integration.md).

Completed nonterminal steps are freshly verified before reuse. Terminal Runtime
resume remains immutable. Evidence/Application composition freshly verifies even
terminal successes; backend execution configuration can be removed for resume,
but verification-required packaging and recorded scientific resources must remain.
Cancellation follows M5 safe checkpoints: before-step cancellation prevents
execution; requests inside a tool call wait for its completion and verification.
Verified fragments survive cancellation and later work is skipped. Existing child
cleanup on interruption remains unchanged; no preemptive cancellation or second
state machine was introduced.

### Evidence, figureless reporting and Application

Reporting explicitly projects this tool; registration alone never grants report
authority. Evidence checks the exact registered result schema/recovery identity,
freshly verifies source steps, and rechecks fragments before manifest projection.
Facts are FASTQ input kind, species/target assembly, processing-library count,
canonical record count, total exact support, artifact contract, backend policy,
upstream version/commit and support definition. Per-library summaries contain
namespace, record count, total support, distinct observed fragment barcodes and
maximum support. They show at most 50 namespaces in deterministic order and an
explicit omitted count. All manifest/BGZF/TBI artifact identities remain represented
within the manifest's 4096-library bound. No barcode lists, reads, qualities,
whitelist contents, fragment rows or full scan vectors enter evidence.

Evidence distinguishes manifest SHA/receipt lineage from full BGZF/TBI hashes,
complete independent record-stream checks and functional tabix queries. Protection
is recorded with existing authoritative-digest and verification-basis metadata.
Observed accepted fragment barcodes are not called or QC-passed cells. Reports
preserve the exact support definition and claim no TSS/FRiP, biological quality,
cell calling, QC, cCRE matrix or raw-derived embedding result.

The deterministic report has preprocessing status/reference/counts, bounded
library summaries, processing interpretation, methods and artifact provenance.
An inspect→prepare report scopes intake readiness to the earlier intake stage.
Existing intake-only prose is preserved. No wall-clock time or new arbitrary
runtime paths enter report content. Existing visualization capability selection
returns no figure kind; the Application composes evidence and report with no
visualization. No Application service or visualization implementation change was
needed. Both remain separate from the scientific tool registry/AgentPlan.

Scripted semantic-v4 Application PLAN_ONLY accepts direct and inspect→prepare
routes with all scientific access/execution forbidden. Guarded tiny synthetic
Application EXECUTE tests cover both routes and publication-before-checkpoint
recovery; each makes one actual patched-Chromap alignment with exact support 301.
Planner-free Application resume with execution configuration removed reproduces
the deterministic report. BGZF, TBI and whitelist corruption cause fresh evidence
failure and no successful report result, while terminal Runtime history remains
unchanged. Prior report files are historical artifacts, not a fresh success claim.

### Local availability, hygiene and deferred scope

A bounded read-only audit checked immediate entries in `/home/likeyi/program`,
its EpiZoo/EpiAgent/research/Descart/jiangqun project directories and their immediate
named data directories (at most 100 entries each). `/home/likeyi/data`,
`/home/likeyi/datasets`, and `Agent/data` were absent. No direct FASTQ candidates
were found in the checked locations. Real biological FASTQ acceptance is deferred;
no chemistry/whitelist was guessed and no broad storage crawl or download occurred.
At the M11.2 checkpoint, full hg38/mm10 Chromap indexes were not provisioned.
M11.6c now supplies those accepted production resources. M11.7 owns real-data
operational acceptance; M11.8 retains biological validation and raw preprocessing
closeout.

The reviewed third-party directory contains only the patch, MIT license and
qualification documentation/metadata. No compiled executable, upstream full source
tree, native genome index, biological dataset, model checkpoint, temporary output,
or credential is included. Qualification metadata is portable and does not set
production filesystem defaults. Accepted b/c/d files remain byte-identical to the
M11.2e starting snapshot.

M11.3 is **BAM → canonical fragments**, not implemented here. Cell calling/QC,
TSS/FRiP, cCRE overlap/matrix construction and raw-derived EpiZoo inference remain
later scope. M11.2 completion does not make raw FASTQ or fragment barcodes valid
EpiZoo cell inputs. Do not begin those capabilities without their separate scope.

### Final acceptance questions and joint review

All fourteen closeout questions were reviewed before commit:

| Question | Answer / evidence |
| --- | --- |
| Application natural-language PLAN_ONLY without executables? | Yes; direct and inspect→prepare, scientific IO forbidden |
| Full Application EXECUTE produces verified fragments? | Yes; three guarded patched-backend Application routes |
| Evidence freshly verifies artifacts? | Yes; independent verifier and projection recheck |
| Corrupt fragments can produce a successful report? | No; evidence/report reconstruction fails closed |
| Observed barcodes reported as called cells? | No; explicit observed-fragment-barcode terminology |
| QC/TSS/FRiP claimed? | No; no such computed facts or quality claims |
| Independent namespaces can collide? | No; context partition and namespace identity retained through artifacts/evidence/report |
| Support above 255 can truncate? | No; checked uint64 support, support-300/301 acceptance and boundary qualification |
| Stock Chromap fallback possible? | No; pinned executable/runtime policy |
| Completed resume unnecessarily realigns? | No; one total alignment per independent processing library |
| Publication recovery unnecessarily realigns? | No; exact receipt recovery, one total alignment |
| Model serializes FASTQ roles/backend/index/flags? | No; reviewed semantic artifact choices only |
| Historical M7 Application regressions included? | Yes; all three included and passed |
| BAM/cell calling/QC/cCRE accidentally implemented? | No; these remain explicitly deferred |

Joint review passes with accepted b/c/d science and lifecycle identities unchanged.
M11.2e production changes are only the explicit evidence/report projections and
combined-report intake wording. Application and visualization composition reuse
their existing interfaces. Complete staged file review and whitespace checks are
required before the combined M11.2 commit; no M11.1 amend or history rewrite.

### M11.2 closeout validation

Tests use the existing `agent` Conda environment with `PYTHONPATH=src`,
`PYTHONDONTWRITEBYTECODE=1` and writable Numba/Matplotlib caches under `/tmp`.
The guarded suites require `RUN_CHROMAP_QUALIFICATION=1` and an explicit local
`AGENT_CHROMAP_QUALIFICATION_RECORD`; default lightweight pytest performs no
backend build/install/network activity. GPU/model acceptance gates remain off.
Counts below overlap and must not be added as independent coverage totals.

| Suite | Result |
| --- | --- |
| M11.2b pure / guarded | 55 / 14 passed |
| M11.2c pure / guarded | 95 / 5 passed |
| M11.2d pure / guarded Runtime | 62 / 4 passed |
| M11.2e evidence (including independent namespaces and bounded summary) | 11 passed |
| M11.2e deterministic figureless report | 5 passed |
| M11.2e Application PLAN_ONLY | 2 passed |
| M11.2e Application completed resume / corruption | 4 passed |
| M11.2e guarded Application direct / inspect DAG / publication recovery | 3 passed |
| Combined guarded b/c/d regression | 23 passed |
| Complete e Application suite with backend enabled | 9 passed |
| Evidence/report/Application regression, including historical M7 Application | 227 passed, 3 gated skips, 3 warnings |
| Historical M7 Application file within that regression | 3 passed |
| Combined b/c/d/e, M11.1, M10/raw, orchestration/providers/planner benchmarks | 2238 passed, 3 gated skips, 3 warnings |

The three guarded Application routes each also exercise terminal Application
resume without aligner configuration. Mutation coverage includes BGZF/TBI/
whitelist drift, manifest mutation, projection-time changes, forged evidence,
and rehashed report support/cell/QC/figure claims. Existing unsupported projections,
processed-H5AD, raw intake and statistical report regressions remain included.
The report/evidence specifications remain version 1; future incompatible scientific
projection changes require a reviewed contract/recovery identity change.

Final complete lightweight regression: **2684 passed, 80 skipped, 7 warnings**,
with `python -m pytest -q` and no exclusions. The 80 skips include the 26 explicitly
guarded Chromap tests; separate guarded runs above passed. Compared with the
M11.2d 2659-pass baseline, this restores three historical Application tests and
adds 22 M11.2e lightweight cases. `git diff --check` and untracked-file whitespace
checks passed. All 46 accepted b/c/d files matched the starting SHA-256 inventory;
54 combined source/test/doc/patch files were reviewed for the commit. No full
reference index, biological data, executable, model or runtime output is included.

## Milestone 11.3a — Producer-neutral fragment boundary

**M11.3a status: COMPLETE.** Based on
`c8cde7edde1ece931b91a37c08162cf30193d44d`, this additive data-layer milestone
introduces strict `agent.scatac-fragments`, schema 2, `scatac-fragments.v2`, and
a common freshly verified streaming interface over v1/v2. It changes no existing
scientific tool, compiler, execution/recovery identity or report projection.
The registry remains at thirteen tools. M11.2 FASTQ execution continues to publish
its unchanged Chromap-specific v1 contract; no persisted artifacts are migrated.

V2 preserves exact reference/ordered-contig identity, explicit library namespaces,
opaque bounded ASCII identifiers including suffixes, positive uint64 support and
checked uint128 aggregates. Five-column libraries have absent strand; six-column
libraries preserve `+`, `-` or `.` with a declared definition. Canonical keys/order
include strand state; duplicate complete keys fail. Coordinates are 0-based
half-open within exact FAI bounds. Physical artifacts are headerless canonical
BGZF with terminal EOF and functional BED/TBI indexes, with complete byte and
record-stream identities. No correction, clipping, aliasing or scientific
transformation is performed by the common interface.

Closed provenance records distinguish prospective external adoption, BAM and FASTQ
production, bind named profile/source/producer-record resource identities,
and preserve explicit support definitions and declared/unspecified processing
claims. Generic v2 verification establishes artifact contents, reference/resource
identities and functional tabix queries. It does not qualify any v2 producer or
independently reconstruct alignment, Tn5 adjustment, deduplication, MAPQ filtering
or barcode correction. Future producer-specific verification must establish
scientific eligibility. A profile hash or the generic verified view alone cannot
authorize that missing producer qualification.

The final acceptance audit corrected a structural limitation: the initial closed
provenance kinds excluded FASTQ. The reserved `fastq_fragment_production` kind
now requires explicit FASTQ/intake/context resource bindings and a producer-record
identity capable of retaining rich closed FASTQ/Chromap metadata. No execution or
migration is implemented. A synthetic test preserves every field and original
byte of a v1 record through that resource binding, including backend qualification,
index/whitelist lineage, decoded FASTQ identities and exact support meaning.
Producer-specific schema validation and recursive lineage checks remain future
integration; generic resource hashing does not establish them.
The audit also reproduced and corrected premature rejection of legacy v1 JSON
encodings in the common reader: accepted UTF-16 and BOM-prefixed v1 manifests
retain their exact bytes. V2's selected verifier keeps its strict UTF-8 contract.

After external-fragment and BAM validation, M11.3d/joint closeout is the default
candidate for new FASTQ publication to converge on v2. This will require rich
provenance construction, encoded source hashing, verification integration and
backward-compatible ToolSpec/result/recovery/evidence/report evolution. Ordinary
downstream iteration needs no producer-kind branch or core fragment-contract
redesign. Historical v1 and persisted-run compatibility remain permanent.

The reader invokes the unchanged verifier for v1 and retains original-version
metadata and exact loaded manifest bytes. Its v1 coverage remains the existing
defined checks, not an upgrade to full raw FASTQ hashing. Iteration is bounded
streaming with artifact consistency checks; observed identifiers are not called
cells. Full contract, API, publication conventions and non-guarantees are in
[docs/history/m11.3a-fragment-boundary.md](docs/history/m11.3a-fragment-boundary.md).

Final acceptance: **114 focused tests passed**; direct M11.1/M11.2/new-fragment
regression **626 passed, 26 guarded skips**; complete lightweight regression
**2798 passed, 80 skipped, 7 warnings**, with no exclusions. Two focused tests
used real qualified local tabix on tiny generated BGZF/TBI artifacts. No BAM
backend, biological input, full-genome index, GPU/model, installation or network
was required. Tracked and untracked whitespace checks passed. All pre-existing
source, test and dependency files are unchanged; no commit or push was performed.

M11.3b external-fragment adoption, M11.3c qualified BAM production and their
producer-specific verification remain future work. CRAM/SAM and M11.4 cell
selection/QC remain unsupported/unimplemented, as do this path's TSS/FRiP,
cCRE overlap, matrix/H5AD construction and EpiZoo inference.

## Milestone 11.3b — Verified external fragment adoption

**M11.3b status: COMPLETE (synthetic acceptance).** Based on
`011f5f50dad2dd98d61f6aee5edff0af08fe5838`, this adds only
`import_scATAC_fragments`, bringing the registry to fourteen scientific tools.
This section supersedes the historical M11.3a deferral of external adoption.
M11.2 FASTQ production remains v1; the accepted v1/v2 domain, generic verification
and common-reader implementations are unchanged. No FASTQ migration occurred.

The sole reviewed profile is `10x-atac-fragments.v1`, explicitly selected by the
caller for Cell Ranger ATAC/ARC logical fragment semantics. Five-column sources
preserve absent strand (`None` in iteration); six-column sources preserve
`+`, `-` or supplied unknown `.`. Mixed layouts fail. Coordinates are already
Tn5-adjusted, zero-based and end-exclusive. Positive uint64 support counts read
pairs including the representative and duplicates; uint128 aggregates are checked.
No support truncation, second shift, correction, filtering or deduplication occurs.

Plain text, gzip and BGZF are detected from bytes, never filenames. Bounded
leading opaque `#` headers are admitted and hashed: 65,536 bytes per line,
1,024 headers and 1 MiB total header bytes. Source identity includes exact path,
complete encoded/decoded/data/header hashes, size, encoding, layout and summaries.
The closed `external-fragment-adoption.v1` record binds the reviewed profile,
explicit human/hg38 or mouse/mm10 reference, namespace, coverage declaration,
transformation policy and canonical identity. No RawIntakeManifest or
LibraryProcessingContext is fabricated. An optional source TBI needs explicit
path/hash binding, BGZF source and successful identity/integrity/functional checks;
there is no adjacent-index discovery. Output always receives a new verified TBI.

One source uses one explicit namespace. Exact safe barcode identifiers, case and
GEM suffixes are preserved; identifiers are not called cells. Declared selection
is `full_export`, `subset_export` or default `unknown`, never inferred. Every
source record is conserved. Exact FAI bounds/order apply without aliases, clipping,
assembly inference or conversion. Canonicalization performs only validation,
external sorting, serialization, BGZF compression and TBI indexing. Duplicate
complete canonical keys fail rather than being merged or summed.

Independent producer-specific verification separately reparses the complete
source and reconstructs its canonical stream, then composes generic v2 output
verification. It distinguishes verified source content, verified conservation,
and declared historical processing. Alignment, MAPQ filtering, Tn5 processing,
duplicate determination, barcode correction and cell calling are not historically
reconstructed. Source/index/reference mutation or any content mismatch fails.
Packaging uses qualified local sort/bgzip/tabix without Chromap or BAM tooling.

Registry metadata provides grouped request-only source/reference/index bindings
and a `scatac_fragments.v2` producer port. V4 remains default and v3 compatible;
no generic compiler/routing/runtime changes were needed. PLAN_ONLY performs no
scientific IO. Exact durable identity and a closed receipt use immutable policy
`import-scatac-fragments-external-v1`; publication is staged, verified, fsynced
and atomic. Exact-receipt recovery freshly verifies all content without rerunning
adoption. Existing cancellation boundaries are preserved. Explicit evidence and
deterministic figureless report projections support Application execution/resume
and never promote arbitrary source metadata to scientific facts.

Acceptance: **114 focused checks passed** (113 new tests plus existing planner
size regression; 76 deselected); directly affected regression **1947 passed,
26 skipped, 3 warnings**; full lightweight regression **2911 passed, 80 skipped,
7 warnings**, with no test exclusions. Synthetic cases exercise real local
sort/bgzip/tabix and a separate real packaging qualification. Complete catalog
prompt/schema sizes are v3 **34,059** characters and v4 **28,451** for the measured
inspection request, retaining scientific guidance. No dependencies changed.

A bounded read-only check of known project/data directories inspected 123 entries
across eight existing directories. It found no clearly identified compatible
biological external-fragment source with required provenance/reference; no data
was downloaded or species/producer guessed. Biological acceptance remains
deferred to M11.8. Full API, identity, resource/verification limits and acceptance
details are in [docs/history/m11.3b-external-fragments.md](docs/history/m11.3b-external-fragments.md).

M11.3c remains BAM-to-v2 production. M11.3d remains joint closeout and review/likely
implementation of new FASTQ-to-v2 convergence. M11.4 cell selection/QC and M11.5
cell-by-cCRE remain unimplemented, as do CRAM/SAM, automatic multi-library/GEM-group
reconstruction, TSS/FRiP, peak calling, matrix/H5AD construction and model inference.
No v2 contract correction was required. No commit or push was performed in this task.


## Milestone 11.3c — Qualified BAM fragments

**M11.3c is complete at synthetic acceptance**, based on
`17d66ac92ec931e0e0980e32f3dd8bbe4a063236`. The new registered tool is
`prepare_scATAC_bam_fragments`, bringing the inventory to fifteen. This section
supersedes earlier BAM-production deferrals; earlier milestone records remain
historical. The full frozen contract is [docs/history/m11.3c-bam-fragments.md](docs/history/m11.3c-bam-fragments.md).

Only `agent-cb-paired-atac.v1` executes: one selected BAM group/file, one processing
library/namespace, human/hg38 or mouse/mm10 with matching source assembly, and
explicit CB/corrected_identifier/already_corrected context. Selecting the profile
explicitly declares unshifted coordinates and retained duplicate pairs. No tag,
filename, reference or namespace inference, raw correction or barcode rewriting.
Unknown/shifted/physically deduplicated histories are unsupported. CB case and
suffixes are preserved; both primary mates must agree. Missing CB excludes a
well-formed pair, while malformed/conflicting CB fails.

The repository-controlled adapter uses pysam 0.24.1 and bundled htslib/samtools
1.24. `_bam_fragment_toolchain.json` pins decoder extensions, package entry/version
files, bundled libraries and resolved linked libraries; runtime identity is
`bd198afb4f2a0faddc6f0de45dd9df236da1f3f16f88f7cb1d8a6956e7b708f5`.
Existing qualified sort/bgzip/tabix are reused. No dependency changes, Sinto,
SnapATAC2, standalone samtools, custom BAM parser or aligner were added.

External QNAME sorting establishes exactly one paired primary R1 and R2 with
consistent RG and reciprocal mate metadata. Missing/duplicate primaries and
malformed tags/CIGAR/reference/mate state fail. Secondary/supplementary records
never add support; supplementary/SA evidence excludes the template. Both mates
must be mapped, same-contig, proper, QC-passing, inward-facing and MAPQ >=30
excluding 255. Filtering is per pair before aggregation. The fixed first-failure
order is unmapped, discordant, improper, qc_failed, split, unsupported_cigar,
geometry, mapq, missing_cb, short_shifted.

CIGAR reference consumption is independently checked. Internal I/D and legal
3′ clipping are supported; N/P and ambiguous 5′ clipping/terminal indels are
excluded. Forward start/end must not exceed reverse start/end; overlap is legal.
Use forward reference_start +4 and reverse CIGAR reference_end -5 exactly once,
with zero-based half-open bounds and no clipping/repair or arbitrary size cutoff.
TLEN is never a coordinate source: both zero or opposite outer-span magnitudes.
Exact BAM SQ names/lengths may be a subset of FAI or differently ordered; present
sequence MD5 is checked against FASTA. Output follows FAI order. All exact FAI
contigs, including mitochondria/scaffolds, are eligible without aliases or regexes.

Only identical `(namespace, barcode_identifier, contig, shifted_start, shifted_end)`
keys collapse. Each eligible primary pair present in the bound BAM contributes
one, including duplicate-marked pairs. No one-endpoint/cross-barcode collapsing,
optical/PCR inference or upstream duplicate-count substitution. Positive uint64
support and uint128 aggregates are checked. Support is not original sequencing
completeness, unique-record count or molecule count. BAM v2 strand is absent;
the unchanged common reader exposes `None`. This is an Agent-defined policy,
not Cell Ranger reproduction.

M10 reinspection remains bounded. Execution additionally binds the full caller-
supplied BAM SHA-256/size, complete decode, header/SQ and projection-stream hashes,
reference/context/intake/profile and stable source snapshots. An identical intake
can relocate under M11.1's existing hash-based binding; the BAM path must still
match the selected intake source. No input index or coordinate order is required.
No input-index verification or historical alignment/correction proof is claimed.

The closed `bam-fragment-production.v1` record occupies the existing v2 BAM
provenance variant and binds policies, runtime, arguments, source/history,
qualification/exclusion counts, canonical summary and output identities. Generic
v2 contracts and processing-status enums were not changed. Historical source
selection remains unspecified. Producer-specific verification independently
redecodes/rechecks pairing, CIGAR endpoints, shifts and exact key/support records,
then composes generic v2 verification. Only low-level IO/decoding, schema and
mechanical sorting are shared with production. Hand-derived fixtures and fourteen
self-consistent but scientifically wrong artifacts test independent fault detection.

Production and reconstruction use bounded projections, two primaries per group
and 64 MiB external sorts, including distinct-barcode counting; scratch is linear
in decoded projections/eligible pairs. Single-record/header htslib allocations
precede post-decode limits. Existing generic v2 distinct-barcode set memory and
hostile-filesystem race limitations remain. No full BAM or per-record barcode
vector is retained. Managed scratch is cleaned on success/handled failure.

Grouped metadata supplies intake/context/reference/BAM identities and the v2
fragments port, with explicit profile and managed output. V4 remains default and
v3 supported; no generic compiler/executor/Application redesign or workflow
completion. PLAN_ONLY opens/hashes no BAM, inspects no reference and launches no
scientific subprocess. Recovery policy `prepare-scatac-fragments-bam-v1` binds
arguments, profile hash and exact durable execution identity. Verified/fsynced
staging publishes atomically; exact receipt recovery freshly verifies everything
without calling production, scanning outputs, overwriting or changing policy.
Existing cancellation boundaries are preserved.

Evidence and deterministic figureless reports distinguish verified source bytes,
Agent transformation and output integrity from declared/unproven upstream
sequencing completeness, aligner correctness, barcode correction, duplicate
retention and prior coordinate history. Observed barcodes are not called or
QC-passed cells. No TSS/FRiP, QC, cCRE matrix or EpiZoo claims are made.

The bounded biological-availability check examined 144 immediate entries in ten
known project/data directories, with no truncation, recursion or downloads. No
candidate BAM/companion fragments was found; M11.8 biological E2E remains deferred.
M11.2 FASTQ still publishes v1 with unchanged recovery/evidence/report behavior;
M11.3a v1/v2 reader and M11.3b external v2 adoption remain compatible. M11.3d is
joint fragments closeout and FASTQ-to-v2 convergence review/implementation. M11.4
is cell calling/QC and M11.5 cell-by-cCRE. No FASTQ migration, CRAM/SAM, generic
BAM broadening or downstream raw-data science was implemented.

Implementation validation before the final audit: **159 BAM synthetic checks passed** within the full lightweight
suite: **3,070 passed, 80 skipped, 7 warnings**, with no test exclusions. All
directly affected intake/reference/context, FASTQ, external/common-fragment,
planning/provider/benchmark, lifecycle and reporting/Application tests are
included. Fourteen forged artifacts passed generic integrity but were rejected
by independent BAM reconstruction. Final review corrected new-code restrictions
on hash-identical intake relocation and valid RG strings containing spaces,
without changing the frozen science or existing domain contracts.

The final acceptance audit additionally corrected runtime qualification ordering
in the BAM verifier: packaging checks precede reconstruction subprocesses, and
decoder checks precede M10 source reinspection during binding. Two added
regressions reject unqualified decoder/sort identities before source processing;
the scientific profile and existing producer contracts are unchanged.

Measured full inspection catalog sizes: v3 prompt **22,150** + schema **15,296**
= **37,446** bytes; v4 prompt **19,998** + schema **10,123** = **30,121** bytes.
The explicit budgets were updated for complete fifteen-tool guidance; no metadata
was removed. The historical M9 benchmark corpus remains unchanged and BAM has
separate v3/v4 acceptance. `git diff --check` passed. No commit or push was made.

## Milestone 11.3d — Fragment convergence and v1 retirement

Fragment-layer convergence: FASTQ, BAM and external fragment inputs now converge
on verified producer-neutral `scatac-fragments.v2`; transitional fragments v1 is
retired from the current runtime. This intentionally supersedes the historical
M11.2/M11.3a–c compatibility statements above without erasing those records.

The existing FASTQ tool publishes schema 2 with a closed, hash-bound
`fastq-fragment-production.v1` producer record (the record's independent schema
version is not the retired fragment artifact version). All accepted M11.2
scientific fields remain: input and reference/index identities, library/group
and role bindings, whitelist identities, decoded FASTQ scans, pinned backend,
fixed mapping/packaging/Tn5/support policies, canonical stream and BGZF/TBI
identities, and exact summaries. The verifier additionally checks encoded
source hashes and freshly recomputes decoded scans. It does not rerun alignment.

Current FASTQ recovery uses `prepare-scatac-fragments-fastq-v2`. Old fragment
artifacts, results and receipts fail closed, without an on-the-fly migration.
Other independently versioned v1 contracts (raw intake, reference/context,
producer records/profiles, receipt envelopes, and run-state compatibility) are
unaffected. Their version numbers do not denote fragments v1 support.

See [M11.3d](docs/history/m11.3d-fragment-convergence.md) for the blast-radius audit,
provenance mapping, common API, semantic comparison, validation and limitations.
No M11.4 or M11.5 implementation is included.

## SRV-2C Gate 2 comparison contract consolidation

The user-authorized product completion builds on `13addae`, with no automatic
commit/push or upstream scientific rerun. General `compare_cell_annotations`
now defaults to unique exact cell-ID matching and records library provenance as
unverified when none was supplied. Explicit shared-library or paired sample-column
scopes remain user declarations; partial scopes and duplicate keys still fail.
No filename, positional mapping or barcode rewriting establishes correspondence.
The earlier mandatory-library rule is superseded for new work.

Selected H5AD observations share `categorical.selected_observations`, which checks
selected storage and legacy category-level dependencies before AnnData decoding.
Modern and legacy encodings preserve exact names, missing codes and ordered cells
without loading matrices. New comparison publications have a distinct profile;
undefined class precision/recall are null, with aggregate definitions unchanged.
Historical strict and mapped profiles, reports and displayed responses retain
original identities and conventions; historical profiles cannot publish new science.

Comparison coverage, count/reference-normalized confusion and qualified three-panel
UMAP use existing scientific/publication/figure owners. Accepted native coordinates
require verified written slots, exact source association and ordered cells. Missing
and unmatched states stay distinct; original and explicitly mapped views retain
separate captions/results. The scoped report under
`agent-data/acceptance/scientific-results/srv-2c/gate2-product-completion-2026-11-08/`
owns actual focused and genuine Firefox/OpenAI outcomes; implementation alone does
not qualify live delivery. Frozen Gate 1 science and completed external Gate 2
artifacts remain protected. Fresh end-to-end reproduction and SRV-3 are not started.

The dated product-completion record ends at bounded CONDITIONAL GO. Genuine
Firefox/official OpenAI strict comparison publishes exact 9,629 matches, the full
null/unmatched coverage and five source-bound figures; ten actual downloads are
verified. Its generated explanation is withheld by semantic attribution review.
The explicit many-to-one continuation remains live-unqualified after a preserved
mapping clarification and one bounded follow-up clarification, without a mapped
Run. Exact identity-map target grounding is corrected in the existing locator;
historical rejected declarations retain their original locator semantics through
the existing repair reader, without rewriting questions or granting execution.
334 maintained affected-domain cases pass; 18 obsolete retired-tool lookups are
separately reproduced against the baseline locator. This does not qualify full
conversational Gate 2 completion. All original science, prior failures and external
evaluation remain exact; code is unstaged/uncommitted, and no next stage starts.

The [Cell Ontology and explanation qualification](../agent-data/acceptance/scientific-results/cell-ontology-and-explanations-2026-11-08/REPORT.md)
did not qualify automatic ontology replacement: pinned CL terminology lookup has
partial coverage, while tested native scOntoMatch alignment has competing-ancestor
and broad-collapse limitations. No ontology resource or automatic enrichment is
installed in production; strict comparison and current explicit mapping remain.
General R5 review wire 4 removes the redundant whole-response veto. Exact bindings,
per-unit factual review, independent partial retention, atomic guidance and evidence
freshness remain. Wrong attribution is an unsupported unit, never an allowed claim.
Genuine Firefox annotation explanation passed; strict-comparison explanation is
partial, not full acceptance. Old scientific values and displayed failures remain
immutable. No scientific rerun, staging, commit or push is performed.

The [Gate 2 final product closeout](../agent-data/acceptance/scientific-results/srv-2c/final-product-closeout-2026-11-08/REPORT.md)
owns the final combined source review and authorized Git result. Native coordinate
lookup matches both accepted path and checksum before checking written slots;
another publication with identical bytes cannot hide the selected source. The
annotation guide distinguishes the accepted MAESTRO Enhanced RP count-weighted
fragment input and native marker-signature scoring from the paper's binary-input
formulation. No annotation algorithm or accepted prediction changes.
Final focused verification records 225 passes with three existing failures and
63 post-correction passes. All 77 previously recorded failures also reproduce on
pure pushed baseline `13addae`, without the inherited patch. Historical Session,
RunStore, freeze, reference and acceptance evidence remain protected. Genuine
strict comparison/figures/downloads and annotation explanation retain their bounded
passes; strict comparison explanation remains partial, conversational mapping
remains unqualified and automatic ontology standardization/harmonization is absent.
The user's final closeout authorizes one coherent reviewed commit and normal push
to `origin/main`; earlier no-commit statements describe the pre-closeout stages.
No new scientific experiment or subsequent roadmap stage is started.

## ALO-1 — Automatic Cell Ontology terminology and comparison

ALO-1 builds on `9e9fe6f7663771c3a0a934cdf71426d794f38d3c` without staging,
commit or push. The [ALO-1 report](../agent-data/acceptance/scientific-results/alo-1-2026-11-08/REPORT.md)
owns the bounded implementation, native qualification, genuine Firefox/official
OpenAI results, preserved failures and limitations. This supersedes the preceding
current manual-mapping and absent-ontology statements for new executions only.

One `standardize_cell_types` interface uses locally installed, checksum-pinned
Cell Ontology through ScientificResourceLibrary. Pronto owns parsing and asserted
`is_a` traversal; text2term supplies lexical candidates. Unique current canonical
names, EXACT synonyms and explicit CL IDs establish terminology identity; ranking
scores never do. Partial/unavailable resolution and missing labels remain explicit.
Optional annotation sidecars preserve native H5AD, scoring and assignment states.
Comparison keeps original strict metrics primary, with separate canonical and
hierarchy metrics over explicitly recorded resolved-pair populations. A unique
observed-ancestor frontier may coarsen terms; CL upper-level abstract terms cannot
coarsen descendants and incomparable ancestors abstain. No common ancestor, user
mapping dictionary, reference-driven optimization or UMAP fitting is introduced.

Current manual mapping parameters, extraction, offers, transformations and dedicated
clarifications are retired. Small scoped readers retain immutable old declarations
and accepted publications; historical profiles cannot publish new science. Exact
already accepted native authorities may be reconstructed only when their complete
record and identity match. Existing deterministic report and figure owners expose
readable terminology/metric tables independently of optional reviewed model prose.
Historical reports and displayed text retain their original meanings.

Genuine PBMC comparison retains 9,629 exact matches and original metrics. Its
prediction terminology resolves zero nonmissing cells; reference terminology
resolves 435. No qualified pair population exists, so ontology accuracy is undefined.
Six source-bound figures, factual tables, actual downloads and restart reads pass.
Model explanation remains partial. Native/software positive hierarchy cases pass;
the separate simulated positive Firefox request fails before a Run at Interpreter
clarification validation. Full live positive hierarchy composition remains unqualified.
Original science, all 500 missing predictions, historical Session prefixes and
protected files remain exact. Fresh PBMC reproduction and later roadmap stages
are not started; stop for final review before Git publication.

## FMI-4B2-B2-R1 motif preparation and delivery

Motif populations bind exact source bytes and role, observed grouping field and
value, species and assembly. The existing preparation controls capture group
selection, coordinate conventions and per-population control assignments.
XSTREME program states determine scientific completion in both execution modes.
The [motif guide](docs/guides/motif-enrichment.md) records scientific inputs,
publication and display. The
[R1 evidence index](../agent-data/acceptance/foundation-model-integration/fmi-4b2-b2/REPORT.md)
records the correction and qualification scope.

## FMI-4B2-B2-R2 motif population identity and controls

Stable population IDs key extraction, native outputs, tables, comparisons and
figure inputs. A pooled population records its selected member populations.
Supplied controls with no usable members require a new exact control selection
or explicit native shuffle. Generic selection controls display observed names
and counts and preserve exact submitted IDs. The
[R2 acceptance record](../agent-data/acceptance/foundation-model-integration/fmi-4b2-b2/REPORT.md)
links controlled verification, reopened results and the unstaged source diffs.
