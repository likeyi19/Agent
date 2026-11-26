# Hierarchical scATAC cell-type annotation

Ask AI Research to annotate the selected scATAC dataset. Specify the specimen
species, tissue, and initial grouping when known. You can select an accepted
clustering or identify the original observation column to use at level 1.
Agent records the exact ordered cells and the initial group's source. A supplied
column records the researcher's grouping and carries its original labels.

## Marker resource and scope

The ScientificResourceLibrary binds the sole installed unified marker reference
automatically. With multiple releases, provide the exact `marker_reference_id`
in a prepared operation or set `AGENT_UNIFIED_MARKER_REFERENCE_ID` to the
deployment's default library ID. Preparation reports absent or ambiguous
resources. A prepared Run continues to use its exact ID if the default changes.

The current deployment uses **phase6b-v2**. To provision another compatible
release, use `ScientificResourceLibrary.install` with kind
`unified_marker_reference`, a schema version of 2, and `database` and
`approved_hgnc` pins containing the absolute path and SHA-256 of each file.
Supply the release version, provenance, label and usage when installing.
The library checks the declared file identities and annotation checks the SQLite
tables and HGNC columns it reads. Ordinary annotation reads support scopes from
SQLite in read-only mode. The publication records the resource ID, version,
provenance, file pins and selected scope.

The species and tissue controls show canonical labels from this database and
submit their corresponding identifiers. Species is required and can be a higher
taxonomic rank present in the database. The positive and unspecified support
records are scoped by exact species equality. Select **I'm not sure** when the
tissue is unknown. This selects the precomputed **ALL** tissue scope. A selected
tissue uses its own precomputed support, including eligible evidence without a
tissue assignment. Distinct publications are counted within each scope. Explicit
declarations use the same canonical option identities.

## Scientific method

- Agent constructs SnapATAC2 Gene Activity once. It defaults to fragment-backed
  construction when native fragments are available on the selected input or an
  accepted, population-aligned ancestor. It uses compatible peak X otherwise.
  Whole, nonnegative floating-point CSR counts within the unsigned
  32-bit range are re-encoded losslessly for the native peak-X call. Suitable
  accepted Gene Activity can be reused with exact ordered-cell provenance.
  Explicit native arguments determine the effective construction where supplied.
- The selected scope and the relevant complete gene vocabulary are loaded once.
  The measured axis uses exact authoritative accessions, canonical symbols,
  aliases and previous symbols with the frozen precedence. Each measured feature
  contributes at most once to a candidate signature. S0-M4 uses the count of
  distinct supporting publications through `1 + ln(max(1, count))`.
- Agent computes CP10k over the full Gene Activity axis, then log1p and
  whole-dataset sample standard-deviation scaling with upper clipping at 10.
  The same signed representation serves every group and sibling comparison.
  Scores use weighted group means divided by the signature's weight norm.
- A unique strictly positive Top-1 supplies the original AGCELL identity. D3
  considers competitors ranked within the top five and a relative score gap
  of at most 5%. It can report a positively scored, equivalent-mapped common
  ancestor supported by the same ranking. The original and reported identities,
  scores, and CL paths remain in the evidence. Missing, non-positive or tied
  leading evidence produces **Unknown**.
- Local refinement uses SnapATAC2 feature selection, Spectral, KNN and Leiden on
  the selected peak population. Omitted Leiden resolution uses bounded ASW.
  The default maximum depth is three levels, including level 1. When suitable
  local peak space is unavailable, Agent can publish the level-1 annotation.
- B-Q3-70 independently scores each child against the full reference scope.
  For each sibling pair with different valid original leaders, Agent measures
  the fraction of cells favoring their own child's leader over the other leader.
  Q3 is the smaller of those two fractions. Ties favor neither leader and stay
  in the denominator. A pair with Q3 of at least 0.70 supports both children.
  All children participating in any qualifying pair are retained. Unsupported
  and native-unassigned cells remain with the parent identity. Q3 measures
  within-data separation between two signatures.

For each attempted parent, the shared matrix worker invokes the four native
operations on the same private AnnData. It reads the exact ordered cells and
selected peak data from the bound source. Each accepted parent unit retains
feature statistics, Spectral coordinates and eigenvalues, the neighbor graph,
Leiden labels, and ASW evidence. Its compact artifact carries local axes and a
peak matrix digest. The final annotation H5AD retains the original global slots.
SnapATAC2 `tl.diff_test` remains a separate registered native analysis.

## Results and follow-up

The annotated H5AD retains the source and adds stable branch identities,
per-level labels, final reported labels, AGCELL IDs, and CL mapping details.
The full evidence files record original and residual membership, effective
native operations, signed candidate rankings, marker support counts, D3 changes,
and sibling comparisons. Cohort-level identities are computational evidence
that can be reviewed alongside the original data.

**Adjust parameters** exposes the depth budget and supported native Gene
Activity and local-clustering settings scoped to their recorded operations.
An annotation-only depth edit can reuse the accepted Gene Activity and UMAP in
a new Revision. **Continue from this result** uses the selected accepted matrix
and its ordered grouping. Accepted historical artifacts retain their recorded
method and remain readable.

When the source includes compatible UMAP coordinates, the annotation H5AD
retains them and Agent can show the hierarchy on that embedding. A requested
UMAP can supply the annotation input when it retains the selected counts,
ordered axes and grouping. Downloads include the AnnData matrix, hierarchy,
annotation evidence, subdivision evidence, and technical report.
