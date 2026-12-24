# Scientific results, reporting and external evaluation

Agent delivers native scientific analysis, cell-type annotation, source-bound figures, readable factual reports and downloads. The fixed-prediction evaluation operation compares cell annotations from different methods on an explicitly aligned cell population. External benchmark policies and independent Gate 2 evidence remain outside Agent.

Scientific Dialogue builds claims from exact accepted outputs in the selected Session and Revision. One provider call generates the answer. Before delivery, the application checks its schema, binds finding citations and both operands of each referenced comparison, and rechecks the evidence for changes. The selected model interprets the science. Valid citations establish the identities of the cited facts and their sources. They cannot verify every assertion in prose.

Follow-up questions can refer to the saved answer from an earlier turn. Empirical findings cite accepted results. General scientific knowledge, interpretations and testable hypotheses can be discussed directly. When a historical result is unreadable, the answer can explain which evidence is missing and interpret the readable results.

Scientific Guidance uses the same generation and citation contract for explanations, including syntheses across up to four selected results. A researcher can discuss an analysis proposal before selecting it. Each option retains its original identity and readable evidence targets. Starting an option hands the selected capability to ordinary planning and preparation, which check the accepted inputs and request missing information. Figures and downloads remain available in the result panel.

## Reference integration and query mapping

AI Research can plan a requested evaluation after analysis in the same Run or
use a selected saved result in a later turn. Integrating a reference and mapping
a query each finish with their own verified scientific publication. Labels in
the input never initiate a benchmark. A failed evaluation leaves the inputs
intact. A combined Run can still fail overall. The usual failed-step rules
allow reuse of verified inputs consumed by the failed step. For independent
accepted Revisions, submit analysis and evaluation as separate requests.

### Train or infer independently

Use a merged reference or combine selected files with `concat_cells`. Identify
the batch field on the merged population. `train_rdi_model` prepares native
TF-IDF and cell sentences, embeds the initial cells, runs OT and GMM matching
and trains EpiAgent_BC. Keep the model parameters, classifier, training record
and any saved checkpoints. `matching.tsv` records cell lineage. `matching.h5ad`
is the training result’s dataset. It holds the ordered sentences, cell
annotations, batch values and `X_epiagent_initial`. Select that dataset in
a later request to analyze, score or plot those vectors directly. Newly
computed TF-IDF is in X. For precomputed TF-IDF the original holds X.
The initial encoder can itself be a fine-tuned model.

Use `infer_reference_embeddings` with that model or with compatible parameters
and an ordered batch mapping. An observation column gives batch membership.
The model mapping assigns the embedding indices. A previously trained model can
be used without the matching files. When available for this exact source and
measurement, matching preparation supplies the inputs to inference.

The conditioned result is `X_epiagent_rdi`. Request `zero_shot` for a pretrained
comparison, including on a reference already holding the conditioned vectors.
Conditioned inference alone preserves an existing comparison without
certifying its model or sampling settings.
Keep the original training model selected to reuse its linked initial vectors
when weights, encoder and sampling agree. With a different initial encoder
the comparison needs the installed pretrained weights. For independent
extraction on the saved matching file use `extract_cell_embeddings` with
EpiAgent and native TF-IDF. It can reuse the initial representation for that
model or reuse its sentences for another compatible encoder.

### Evaluating a saved reference

Use `evaluate_reference_integration` on an H5AD with the selected
representations. Choose one or more `metrics` and optionally
`representations` as lists or comma-separated values. The default representation
is `integrated`. Also available are `initial`, `zero_shot` and `pca`. Use `use_rep` to
name an exact obsm slot instead. For batch metrics select `batch_label` if
the batch field was not recorded. For example, ask
“Compare integrated and zero_shot using iLISI” or “Integrate by study, then
report ARI against cell_type at resolution 0.8 and plot UMAP.”

| Requested analysis | What it uses |
| --- | --- |
| `nmi`, `ari`, `ami`, `homogeneity` | Leiden partition and complete biological annotations selected by `label_key`. NMI and AMI use arithmetic averaging. |
| `kBET` | Native scaled scIB batch mixing within complete `label_key` strata. |
| `iLISI` | Native scaled scIB graph LISI with recorded batches, k0 90 and no subsampling. No annotation required. |

Clustering uses fixed `resolution` (default 1.0) or an independently specified
`target_cluster_count`. The latter searches 0.05 through 8.0 by 0.05 with
0.001 steps across crossings. Neither the count nor the resolution comes from
evaluation labels. Graphs use up to 15 neighbors for embeddings and 10 for PCA,
capped at the number of cells minus one. The seed defaults to the recorded RDI seed or zero. An explicit
`neighbors_key` selects an existing Scanpy graph for Leiden on one representation.
The PCA baseline uses up to 50 components on up to 50,000 cCREs ranked by
summed native TF-IDF. Batch metrics use scIB embedding mode with its own graphs.
Unavailable scores carry reasons and have no numerical interpretation.

`metrics.json` records settings and scores. `comparison.h5ad` contains the
cell axis, selected annotations, newly computed PCA and derived partitions
as applicable. Reuse the original for existing embeddings. Use
`evaluate_cell_clustering` for an existing fixed partition.

For ordinary analysis and plotting, choose a representation and use Scanpy
neighbors and UMAP or select an existing layout. Branch from the same
reference for multiple representations. Each layout can be colored by several
categorical or numerical fields. Recoloring uses the selected coordinates
directly. Scores and plots can each be requested independently.

### Mapping and evaluating queries

Use `map_query_data` with a linked integrated reference or a separate
`reference_path` and model. The `infer` value of `query_task` produces
unconditioned query embeddings alone. The default `map` can also use
precomputed vectors. The reference and query slots are `X_epiagent_rdi`
and `X_epiagent_qdm`. Their respective `uns.epiagent_rdi` and
`uns.epiagent_qdm` metadata identify the same model and ordered vocabulary
by SHA-256. Query inference records `batch_ids_supplied=false` under
`inference`. Preserve the effective encoder settings and TF-IDF identities.

Explicit query settings take precedence over the selected reference’s
annotation and inference settings. Remaining defaults come from the model
or the native operation. Remap a saved query with a compatible reference,
another annotation or a different neighbor count. The new result replaces
the earlier QDM votes and retains the original query annotations.

Select `transfer_labels=false` for neighbors alone. The mapping retains
query annotations and supplies ranked reference neighbors for squared L2
and cosine similarity. To make a shared layout, choose `query_task=joint`
on the saved query and its reference. The joint dataset carries the source,
original cell ID and available reference labels and query votes. Fit one
layout on `X_epiagent_qdm` for all requested colorings. Use the original
mapped query alone for prediction counts and accuracy.

`map_query_data` uses only reference annotations for voting. A mapping without
usable reference annotations still provides embeddings and both neighbor lists.
Agreement between predictions cannot establish accuracy. For explicit
classification, select the mapped query as the prediction source and specify
the original query truth field as `reference_label` or supply a separate
cell-ID-aligned reference. Use `prediction_label` to select any prediction
column, including one already in the query before mapping. This also works
when mapping produced no transferred labels. When only the method is named,
the planner can select the published L2 or cosine role (`prediction_method`)
without guessing a column name or neighbor count. Comparing two prediction
fields measures label agreement. Only independent reference labels support
an accuracy interpretation.
For both methods request two `evaluate_cell_predictions` classification steps
using the same mapping. For example, “Map this query, then evaluate L2 and
cosine separately against the query’s curated_type column.” Each assessment
has its own scores, alignment and figures.

## Fixed cell annotation evaluation

`evaluate_cell_predictions` accepts label observations in the same H5AD, in separate H5ADs, or in CSV or TSV label tables with an explicit cell ID column. Agent can resolve a unique producer-declared prediction or the sole label field of a separately selected source. In a shared dataset, a remaining metadata column alone does not establish either role. If the role is unclear, Agent asks for the field or a separate reference. The researcher can select any actual label field, including one of several distinct published annotations. Separate inputs may differ in feature space and ordering. All selected prediction IDs must exist uniquely in the reference. Additional reference cells are reported in the coverage denominator.

Original evaluation compares the labels as stored and requires no ontology. Standardized evaluation also reports a separate score after applying unambiguous Marker identities, accepted annotation identity metadata, or exact evaluation-scoped declarations keyed by `prediction` and `reference`. Unresolved labels retain their original comparison identity. Hierarchical evaluation additionally reports exact biological identity, strict broader compatibility, finer predictions that the reference cannot establish, unavailable labels and unresolved relationships. A shared ancestor supplies no exact credit. The managed Cell Ontology graph provides `is_a` relationships. A researcher can declare specific incompatible pairs for this evaluation. Other non-nested concepts remain unresolved.

Missing and explicitly abstained labels remain in the selected cell population. The report records their status by side, coverage, and the denominators for the metrics. Status fields and explicit abstention declarations identify abstentions. Text such as `UNK` and `Unknown` remains a literal category unless the selected data or the researcher declares its status.

Classification publishes Accuracy, Macro-F1, Micro-F1, Weighted-F1, balanced accuracy,
Cohen’s kappa, evaluated and correct cell counts, coverage, and per-class precision, recall,
F1 and support. The default figures are the count and reference-normalized confusion
matrices, per-class metrics, reference versus prediction composition, and a Sankey diagram
of aligned label correspondence. When valid existing UMAP coordinates cover the selected
cells, both annotation panels use that same layout. A separate exact coordinate artifact
can supply it. The evaluator skips the UMAP comparison when no suitable layout is available.
Downloads include the cell-aligned table, both confusion matrices, exact flow data, and
any applicable identity mapping and hierarchy evidence.

Use the same operation with `evaluation=label_correspondence` for general ordered
categorical stages. Pass the ordered `label_stages` fields as a list. Unqualified fields
come from the primary H5AD, `reference.field` addresses a selected reference H5AD, and
`source.3:field` addresses the fourth captured attachment. Stages can revisit a source.
Every stage joins the primary population by exact cell ID. The TSV and JSON preserve
each adjacent correspondence and its counts. Plotly and Kaleido export the figure as
PNG and SVG in the
[managed runtime](../../requirements/evaluation-figures.txt). Historical observation
statistics Sankey publications remain available from their original results.

Scientific figures keep labels verbatim. On rendering hosts, install the Noto
Sans CJK regular and bold faces so Matplotlib, native Scanpy plots and Kaleido
can use the same CJK fallback alongside their existing Latin fonts. Sankey SVG
keeps editable text and uses fonts available to the viewer. The PNG carries the
rendered glyphs and can be viewed without installing the fonts.

EpiAgent and EpiZoo classifiers publish quantitative progress through the existing native inference observer. The counter updates after the native loop has collected each batch on the host, including the final partial batch. The same attempt-scoped progress and cancellation state feeds the Web panel.

## Accepted native handoff and delivery

The SRV-2C replacement derives a transient cell-result view from accepted RunStore
records, publication contracts, native function identity, actual written slots and
exact dependencies. Native Leiden groups and native 2-D UMAP coordinates can be
reused across turns. Custom supported keys retain their names; independent returns
and inherited fields are not newly computed slots. A loose H5AD with similarly
named fields has no accepted computational authority. Dedicated analysis and
historical figure identities retain their meanings.

Scientific execution intent distinguishes exact `input_results` from descriptive
`references` and requested presentation. Exact scientific selections use only the
selected captured-current results' existing qualified prior-output bindings.
They take precedence over the optional broad `context=current` offer; a coarse
`context=none` does not erase an explicit scientific selection. Presentation alone
never enables execution. The same selection/authority owner serves plan-only
input preparation and execution-time revalidation. Historical descriptions cannot
alias same-named current files; select the intended scientific base through the
existing navigation before reusing it. Saved historical responses remain exact.

Selecting files preserves their identities and order. Capability discovery can
return only the target and candidate tools. Planning receives the selected files
as opaque handles alongside the selected tool definitions. The plan binds these
handles to inputs in scientific order. Explicit assignments remain visible.
Historical uploads remain candidates until this task assigns their consumer roles.
Executable admission records the selected upload attribution explicitly, including
its absence; execution does not fall back to a candidate group. Accepted inputs
keep their PriorOutputBinding ancestry without inheriting old raw-upload roles.
Only consumed files require current registration/byte checks. Newly assigned roles
are checked after binding, again after planning, and at actual source consumption.

The existing renderer can display native Leiden UMAP and later compatible
annotation colors using the same exact coordinates. Source ancestry and ordered
cells must agree. Composition and marker/RP panels use actual annotation evidence;
unassigned labels remain missing categories. Rendering creates neither a synthetic
analysis result nor another scientific Run.

`MatrixDownloadPreparer` checks space for known source snapshots and charges
temporary files as they grow. Each file releases its bytes on shrink or close.
Filesystem free space already accounts for materialized files. An unfinished
HDF5 derivative shares the remaining capacity with other downloads.
Defaults allow two transfers, 16 GiB of temporary space in total,
2 GiB of logical HDF5 storage and 16 MiB per decoded chunk. Source, destination
and checkpoint byte ceilings apply only when explicitly configured. Operators may set
`AGENT_DELIVERY_SOURCE_BYTES`, `AGENT_DELIVERY_DELIVERED_BYTES`, `AGENT_DELIVERY_CHECKPOINT_BYTES`,
`AGENT_DELIVERY_LOGICAL_BYTES`, `AGENT_DELIVERY_CHUNK_BYTES`,
`AGENT_DELIVERY_TEMPORARY_BYTES` and `AGENT_DELIVERY_TRANSFERS` with finite positive
integers. Checkpoint-specific limits remain separate. Configuration does not alter
scientific admission or annotation capacity.

The same private snapshot, streaming, privacy export and checksum owners serve
native matrices and other supported scientific exports. Both source and delivered
checksums remain explicit; a privacy export may change encoded bytes while
preserving exact scientific values and axes. Capacity is held until the transfer
closes and released on failure. SRV-2C exercised the accepted 1,126,032,034-byte
native H5AD using a 2 GiB source/destination policy, with exact count/axis/coordinate
comparison. This is local engineering evidence, not a new Firefox acceptance.

The [implementation report](../../../agent-data/acceptance/scientific-results/srv-2c/implementation-2026-11-07/REPORT.md)
records the original handoff acceptance. The subsequent
[execution-safety report](../../../agent-data/acceptance/scientific-results/srv-2c/execution-safety-2026-11-07/REPORT.md)
qualifies aggregate Python/R containment and supersedes that earlier blocker.
The [engineering closeout](../../../agent-data/acceptance/scientific-results/srv-2c/closeout-2026-11-08/REPORT.md)
records final review, commit/push and the conditions for a separately authorized
Gate 1 continuation. Containment does not guarantee full-data annotation success.


SRV shifts development from broad tool integration to useful, interpretable,
reproducible research workflows. The Agent paper should evaluate workflow
reliability, researcher effort and scientific utility, while attributing native
algorithms and foundation models to their original authors. EpiZoo, EpiAgent and
other packages have equal architectural status; actual scientific applicability
and available registered operations determine use.

The three long-term research objectives are to:

1. Lower the barrier to single-cell epigenomics analysis through natural language.
2. Automate labor-intensive scientific research workflows.
3. Support new scientific discoveries.

The Agent is the research subject; native packages and foundation models supply
scientifically appropriate methods without privileged architectural status.

## Active roadmap

After cleanup review and commit, run a fresh PBMC10k workflow in a new Session from original fragments through QC, matrices, analysis/clustering, UMAP and native annotation. The acceptance ends with Agent's scientific evidence, figures, reports and downloads. Reference-label mapping and accuracy/F1 benchmarks belong to independent external scripts. The fresh experiment and later EpiZoo/EpiAgent research have not started in this cleanup.

## Independent research evaluation

Original datasets, frozen scientific predictions and independent benchmark scripts/reports are preserved outside active Sessions. Product cleanup does not change their mapping policy, metrics or figures. No benchmark workflow is registered in Agent.

The separate [SRV-1/R5 context report](../../../agent-data/acceptance/scientific-results/srv-1-r5-context/REPORT.md)
records removal of the former hard 32 KiB evidence rejection. That size is now a
preferred organization budget: optional automatic detail and unsolicited delivery
descriptions can be omitted with disclosure. Requested detail, figure provenance,
selected export contents and necessary accepted summaries may exceed it. Repeated
field definitions share their existing reviewed meanings; source facts and citations
are not merged. Each target uses the existing 128-field owner allowance, with room
for requested detail, rather than sharing 64 slots across all selected results.
Existing source/fact/view limits remain. The complete prompt, response schema and
16 KiB answer reserve have a 1 MiB operational resource ceiling. This is an Agent
resource policy, not a model token-window estimate. Model capacities and tokenizer
ratios are not invented; actual provider limits use ordinary request/error handling.
Provider rejection, resource-budget refusal and factual-review withholding remain
distinct, while accepted science and saved historical responses are preserved.

## Result experience

The existing result selector shows exact saved responses, native annotation distributions and assignment states, and source-bound figures. A readable deterministic annotation report shows accepted counts, data context, actual native method and limitations; source matrix/analysis sections retain feature counts, preprocessing and clustering parameters. Candidate scores, RP/marker support and provenance remain accessible in evidence and methods. Missing/ambiguous assignments remain missing, and scores are not calibrated biological probabilities.

The gallery displays distinct, source-bound figures from the selected
result or requested presentation; full files also remain in Downloads & reports.
Showing multiple figures does not select a new scientific result. Duplicate report
copies use their manifest and figure identities. Historical previews and requested
output choices retain their existing associations. An unavailable PNG is reported
as a preview failure; it does not trigger computation. Full-size figure inspection,
provenance and downloads use the existing artifact endpoints.

The presentation does not add missing scientific steps. An accepted UMAP is needed
for a UMAP figure. Recoloring requires an exact qualified cell correspondence.
Missing UMAP, gene activity, QC observations or compatible reference labels cannot
become figures or accuracy estimates by requesting a report. Gene Activity and ArchR gene scores are accessibility-derived activity estimates, not measured expression;
marker evidence used in annotation is dependent evidence. Existing native motif,
peak and sequence figures retain their recorded meanings.

Methods, effective parameters, full accepted facts, technical reports, source
identities and downloads remain accessible in disclosures. No stored report,
scientific artifact, historical displayed response or acceptance identity is
rewritten by the presentation. Download requests are not local delivery receipts.

## Annotation figures and remaining coverage

Current annotation figures are described in the
[cell-type annotation guide](cell-type-annotation.md). They use accepted Gene
Activity, recorded positive native markers and exact accepted global UMAP where
available. Composition, marker dot/heatmap/feature panels and branch relationships
have explicit bounds. Level selection is presentation-only. Old RP plots remain
historical artifacts and are never relabeled as Gene Activity.

SRV-1 remains open. Barcode QC already publishes length histograms and per-barcode
metrics, but automatic QC distributions/scatter and selection-retention figures
remain gaps. Replicate DA retains native statistics and exports but lacks dedicated
volcano/MA and replicate diagnostics. Native chromVAR accessibility patterns and
MACS3 peak distributions already exist; motif-hit context, sequence logos, genomic
peak context and cross-result motif/peak figures remain separate work. Sequence
prediction/design/generation retain their existing model-specific score, edit and
composition figures; attribution, cross-model calibration and richer observed-
measurement diagnostics are not added here. Native package computational results
do not automatically expose every upstream plotting API. No external evaluation
or advanced EpiAgent/EpiZoo experiment is started by SRV-1B.

## Owners and scientific principles

Reuse Registry planning, the Executor, scientific owners, ScientificResourceLibrary,
Session/RunStore/Revision acceptance, R5 evidence binding and Web result/artifact
owners. Scientific task requests and explicit native-function requests remain one
Agent. Presentation composes accepted evidence after execution; it grants no new
scientific authority and never reruns algorithms to improve appearance.

Use native algorithms, actual measurement units, exact cells/features/references
and effective parameters. Never silently substitute methods, infer missing
processing history or fabricate confidence, significance or biological conclusions.
Keep sparse matrices sparse. Preserve accepted history and protected data. Remove
redundant presentation restrictions within the affected boundary, without adding a
parallel report engine, result catalog, storage system or speculative framework.

Each increment needs bounded completion criteria, focused verification and clearly
classified genuine, simulated and historical evidence. External evaluation
labels stay out of the initial planning, annotation and parameter selection;
preserve the completed results before introducing a comparison reference.
Missing prerequisites and failed or inconclusive analyses remain part of the
evaluation record.
