# DNA motif discovery and enrichment

Use `analyze_motif_enrichment` in AI Research for DNA from a FASTA file,
genomic intervals, or an accepted cCRE landscape. MEME Suite 5.5.9 XSTREME
runs MEME and STREME discovery, SEA enrichment, native motif annotation and
clustering, and native FIMO when applicable.

## Inputs and reference selection

- Attach FASTA, BED, or a CSV/TSV table with `chrom`, `start`, and `end`.
  A table can also include `species`, `assembly`, `coordinate_system`,
  `strand`, and a selected column for group labels. BED uses zero-based,
  half-open coordinates. A headered table requires its coordinate convention.
- Interval analysis binds a compatible indexed FASTA to the declared species
  and assembly. The application offers multiple qualified versions when they
  share the requested labels. Use the declared reference version appropriate
  for the coordinates. A supplied FASTA can use a selected motif collection
  without an assembly.
- State which attached file is primary, which is a second study population,
  and which is a control. Each source can have its own scientific
  declarations. Groups in a table are independent unless pooling is
  requested. For grouped FASTA, `input_options.<role>.fasta_groups` maps
  exact first-token record IDs to group names, where the role is `primary`,
  `second`, or `control`. To restrict a grouped source, supply the exact
  group labels in `input_options.<role>.groups`. A grouped control must name the corresponding
  study groups. A single ungrouped supplied control can serve all study groups.
- For an accepted cCRE landscape, select the actual original or refined
  groups, species, and regulatory category. Refined groups use their confirmed
  labels. The analysis reads the original member tables and retains genomic
  members that share a joint token. A new landscape must be published before
  choosing group identities that depend on its results.

The preparation owner extracts complete intervals from indexed FASTA. BED
strand `-`, or a table strand column with `-`, requests reverse
complementation. The sequence-record table retains both original coordinates
and the coordinate convention alongside stable FASTA identifiers. An
invalid coordinate or unresolved contig blocks its group and appears in that
table. A group with zero records has an explicit empty outcome.

The scientific library selects versioned DNA motif collections by applicable
taxa. The existing JASPAR 2026 CORE vertebrate PFM and its metadata are usable
for both human and macaque. Register other JASPAR-style CORE resources through
the existing motif collection installation interface. The official
`jaspar2meme -bundle -pseudo 0` utility converts the selected PFM. The
library caches the derived representation by exact resource and converter
identity. Preparation checks accession versions, widths and probabilities.

## Native statistics and figures

| Setting | Default |
| --- | --- |
| Alphabet | DNA |
| Control | Native shuffle unless a control is supplied |
| Shuffle and Markov order | 2 |
| Seed | 0 |
| Discovery widths | 6–15 bases |
| XSTREME inclusion E-value | 0.05 |
| Discovery and scanning | Native MEME, STREME and FIMO behavior |
| Cross-group Tomtom reporting | q-value ≤ 0.05 |
| Figure metric and display count | −log₁₀ SEA P-value, up to 20 motifs |

XSTREME passes an explicit control to its native consumers. With a shuffled
control, SEA and STREME create their controls internally. The native report
and log record the shuffle and holdout behavior. The archive contains the
Markov background model and any supplied control FASTA. MEME Suite 5.5.9 does
not write the internally shuffled control to a FASTA in this workflow.

For multiple groups, separate SEA runs measure the common known panel using
the corresponding primary sequence inputs, explicit controls when supplied,
and the recorded XSTREME Markov model, order, seed and motif pseudocount.
XSTREME can report discovered motifs alongside known hits filtered by the
configured enrichment E-value. Its per-tool discovery evidence and
accuracy indicators are retained separately.
`--pvalue --thresh 1` requests panel-wide reporting. Missing evaluations
retain empty statistics. Accession and version establish comparison
identity, and SEA statistics in the common panel have a known-only
multiple-testing family. The scatter plot compares independent enrichment
evidence. The side of the bilateral figure denotes the group.

Tomtom compares the native MEME and STREME discovery matrices separately
across groups. Its results retain query and target orientation, offset,
overlap, P-value, E-value and q-value. Motif enrichment and motif similarity
supply sequence evidence. Experimental binding, regulatory activity and
functional conservation require additional evidence.

Changing only the figure metric or motif count in the result editor
regenerates PNG and PDF from the accepted statistics, without XSTREME, SEA
or Tomtom execution. Q-values and enrichment ratios are available as
alternative figure metrics.

## Results and direct native calls

Download the native ZIP to open a report offline. Extract the archive and
open `group-1/xstreme/xstreme.html` with the adjacent folders intact.
The archive also contains controls, original sequence mappings, intermediate
reports, matrices, site outputs and native command receipts. The application
serves native HTML within the downloadable archive. The normalized tables,
matrices, figures and report metadata are available independently.

Use **Native Functions → MEME Suite** to choose `xstreme`, `sea` or
`tomtom`. Bind the input files to the selected native operands. For
XSTREME and SEA, `p` is primary FASTA, `n` is optional control FASTA,
and `m` is MEME-format motifs. Tomtom takes query and target motif files.
Omitted options use native defaults. The native call has no Provider
interaction and produces a downloadable native report directory.

## Runtime setup

Use a separate MEME Suite 5.5.9 installation and point `AGENT_MEME_BIN` at
its `bin` directory. A default operator deployment looks for
`runtimes/meme-5.5.9-qualified/bin` adjacent to the scientific library
directory. The official source distribution can be configured with
`./configure --prefix=/absolute/path/to/meme-runtime` and built with
`make` and `make install`. See the upstream instructions for native
dependencies, including Perl, XML libraries and logo rendering utilities.
Confirm that SEA produces both a valid HTML report and its TSV before
qualifying a runtime. The application applies its usual native memory,
CPU, timeout and cancellation controls.

[MEME Suite release and installation](https://meme-suite.org/meme/meme-software/) ·
[XSTREME](https://meme-suite.org/meme/doc/xstreme.html) ·
[SEA](https://meme-suite.org/meme/doc/sea.html) ·
[Tomtom](https://meme-suite.org/meme/doc/tomtom.html) ·
[JASPAR conversion](https://meme-suite.org/meme/doc/jaspar2meme.html) ·
[JASPAR 2026 resources](https://jaspar.elixir.no/downloads/)

## Selecting sequence populations and controls

Agent observes supported interval table headers and population values before
extracting sequence. When several grouping fields are plausible, select the
actual field or choose the entire input without stratification. The available
population labels show the observed record counts and the species and assembly
when present. The result separately records the extracted sequence count and
bases. Population identities also bind the source checksum and input role, so
equal labels from different inputs, references or species retain separate
populations. An exact list, or an explicit request for all groups, resolves
group selection. Pooling requires an explicit selection.

For multiple available control populations, assign an exact control to each
primary population. You may reuse one control across rows or explicitly
choose native shuffled controls in individual rows. A single supplied control
is ordinarily shared. Controls keep their own coordinates and reference and
may be from a different species. A pooled study has one effective control
selection. Original groups and exact correspondence are recorded in the
publication. A table without a trusted coordinate convention prompts for a
zero-based half-open or one-based closed declaration before extraction.

An explicitly declared landscape member subset uses original member IDs by
source role in `motif_member_ids`. The registered population and selected
scope are recorded separately. The full selected group and category remain
the default. A confirmed upstream mapping can establish exact future group
labels for preparation. The native consumer reads actual membership from the
new publication. For groups that cannot be determined until clustering
publishes, continue from the accepted upstream result and select actual groups.

Native XSTREME execution records program exits, timeouts, and explicit
disables. A normal exit with zero motifs is a valid completed analysis. A
normal exit with an internal component failure yields a partial result and
preserves available native artifacts. The rank plot shows each motif's SEA
family and the configured XSTREME reporting E-value separately. The common
panel scatter labels representative large differences and motifs with strong
evidence in both populations. Its axes describe independent enrichment.

The qualified MEME binary reports that parallel MEME was not configured and
runs serially when passed `-p`. The operator deployment retains its qualified
serial configuration.

Population IDs key execution and downloaded comparison records. Display labels
can coincide while each population keeps its own FASTA, native output directory,
statistical rows and figures. The sequence record maps each original population
to its effective analysis population. Explicit pooling records the identity of
the selected population set. Display-only edits can also read older accepted
tables using their recorded group labels and statistics.

An empty supplied control or a selected control with unusable intervals pauses
preparation for an exact control choice. Choose another available population
in the supplied input or explicitly choose native shuffle for the affected rows.
To change the captured file, attach its replacement to a new request. When no
control was supplied, XSTREME uses its native shuffled background.

## Acceptance scope

The researcher independently accepted FMI-4B2-B2, R1 and R2. Verification
covered the original and refined cCRE landscapes, deterministic population and
control selection, and direct Native Functions execution with zero Provider
calls. Scientific evidence uses the published result. Figure-only edits reuse
its accepted statistics, and the original artifacts retain their recorded
identities.

The human–macaque check of species-specific populations used 36 of 84,951
human members and all 10 macaque members. It qualifies the technical workflow
on those subsets. The qualified runtime is serial. Unknown future Louvain
groups require publication before exact selection. The
[final acceptance report](../../../agent-data/acceptance/foundation-model-integration/fmi-4b2-b2/REPORT.md)
records those limits, the inherited regression failures and the Firefox
delivery check on the accepted composition result.
