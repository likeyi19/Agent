# Transcription factor target enrichment

AI Research uses `enrich_transcription_factor_targets` for official offline MSBio
analysis, Metascape input preparation and report import. The enrichment
collection is MSigDB `Transcription Factor Targets` (category 16).
[Metascape source catalog](https://metascape.org/gp/index.html#/menu/data_source_logging)
[MSBio installation and licensing](https://metascape.org/gp/Content/MenuPages/msbio2.html)

## Prepare gene lists

Supply inline IDs, named lists, or a plain gene list or compatible CSV/TSV gene
table. A grouped gene table can declare the exact gene and group columns. Input
species and identifier namespaces can be recorded as declared. Metascape handles
the submitted identifiers and its native mapping and duplicate processing.

You can also select the candidate-gene output of an accepted variant
prioritization or driver-gene enrichment result. Each recorded model, reference
population and selected cancer stratum retains a separate gene list. The source
table supplies the GENCODE symbols and gene IDs from nearest-gene assignment.
All high-impact assigned genes are eligible, including genes outside COSMIC
Tier 1. Agent deduplicates the symbols within each candidate list and records
the original gene IDs, membership counts and source identities. It also records
whether an empty candidate group was evaluated. Agent reuses the original
candidate publication and its verified checksum.

Download `metascape-input.csv` and `gene-lists.json`. The CSV uses one named list
per column. For a manual analysis, submit the CSV through the official Multiple
Gene Lists interface, select **Transcription Factor Targets** in Custom Analysis,
and use the native default background. Retain the exact submitted file, the
downloaded ZIP, and any available job settings, version and species information.
[Metascape user guide](https://metascape.org/gp/Content/MenuPages/manual.html)

## Run the installed MSBio analysis

With a qualified private MSBio installation, ask AI Research to run TF target
enrichment or select action `native`. Agent passes the exact prepared lists to
MSBio, selects category 16 for enrichment and QC, and uses its default
background. MSBio handles single and multiple lists through their documented
CLI formats. Optional `msbio_parameters` cover the native source and analysis
taxonomy IDs, ID type and filtering settings. One multiple-list call uses a
common source and analysis species. If several releases are installed, select
the MSBio resource.

The scientific result records `native_completed` for a completed MSBio job,
`prepared` for an input export and `imported` for a user-supplied report.
Download the original native output members, including the MSBio report ZIP
and annotation workbook when emitted, along with the prepared input and
provenance. A successful native job can produce no reported TF terms.
Native Functions lists **MSBio → sms.sh** on a qualified installation.
Select a native input file and use the single-list switch if the file uses
the native single-list format.

## Import and inspect a report

In AI Research, select the accepted preparation and attach the original
Metascape report ZIP and the exact input submitted for that report. Ask Agent
to import the TF target results. To import an earlier report, supply its
original lists with the exact submitted input and ZIP. CSV submissions are read
by default. Select TSV for a tab-delimited submission.

Agent checks list names, identifiers, order and multiplicity against its
prepared lists, and checks native result labels against those lists. The archive
and submission are preserved. The job-to-file pairing comes from the researcher.
The importer reads the native TF category CSV under `Enrichment_QC` and the
per-list rows under `Enrichment_QC/QC_GO_AllLists.csv` or
`Enrichment_GO/GO_AllLists.csv`. It publishes the available per-list statistics
and native membership indicators with category and term IDs. Additional
native materials, including annotation or mapping reports, remain in the
archive. Unavailable settings and database versions remain unspecified.

Native `LogP` and `Log(q-value)` are base-10 logarithms. The figure uses
`−log₁₀(P)` and a raw `P = 0.05` reference line. For two lists, a line joins
values only where both endpoints are reported, and paired terms are ordered by
the signed change in displayed significance. A blank result cell means the
export has no corresponding result. The difference is descriptive enrichment
significance and provides no test of activity change. Edit **top_terms** on
an accepted computed or imported result to redraw using its saved statistics.

## Offline availability

The official registration page advertises the current package and provides
the licensed installation download after login. The official MSBio2
instructions use `bin/install_sms.sh`, `msbio2.sif` and `bin/sms.sh` for
Singularity and `bin/ms.sh` for Docker. The vendor supplies scripts, database
dependencies and the license with the offline package workflow. For operator
review, place the original registration ZIP and any separately provided SIF
under `agent-data/resources/runtimes/msbio/incoming/` on the private host.
Register the qualified image, database inventory and exact private runtime files
with the ScientificResourceLibrary. Agent runs the container in its existing
systemd user cgroup. The vendor's single-host serial execution requirement
applies to Singularity. Keep this runtime and its license files on the private
research host. The public Metascape site provides manual submissions.
[Registration](https://metascape.org/msbio/) · [MSBio2 instructions](https://metascape.org/gp/Content/MenuPages/msbio2.html) · [Metascape FAQ](https://metascape.org/gp/Content/MenuPages/faq.html)
