# Gene Ontology enrichment

In AI Research, request GO enrichment of a gene list, a gene table, named gene
sets, or homologous genes from an accepted macro-cCRE result. The registered
`enrich_gene_ontology` operation uses the pinned GOATOOLS runtime and publishes
a result through the ordinary Session and Revision flow.

## Gene sets and backgrounds

Paste an explicit comma-separated or newline-separated list, attach a
headerless text list (`.txt` or `.list`), or attach a headered CSV or TSV.
Gzip versions work for each format. A one-column table uses its actual header.
Multi-column tables default to `gene_id`. Select a different column by its
exact header. Select a grouping column to analyze each named group. For an
ambiguous attachment, Preparation offers CSV, TSV and headerless list as
explicit choices. A table can declare `species` and
`identifier_namespace` on each row. The structured `gene_sets` parameter
accepts named lists or objects with `genes`, `species`,
`identifier_namespace`, and optional `background`. Species can be provided
by name where recognized or by NCBI taxonomy ID. Gene identifiers can be
`ncbi_gene`, `ensembl_gene`, or `gene_symbol`.

The default background contains all genes with a valid positive association
in any namespace in that species' selected resource. A custom background can
be shared or supplied per named set. Its species must match its study. It may
use a different identifier namespace. Study and background each resolve into
the annotation namespace using the appropriate versioned mapping. Omitted
background declarations inherit unambiguous study declarations. Preparation
asks for the background namespace when a shared background would otherwise
inherit competing values. Custom backgrounds retain resolved genes with no GO
associations. The effective study is the intersection of the resolved study
and background. The mapping table retains duplicate input rows and marks
unresolved and ambiguous IDs. Different groups and species have independent
tests. Explicit pooling combines groups within species with matching study
namespaces and matching custom background identities and gene sets.

Accepted macro-cCRE homologous-gene tables supply their exact published grouping,
species, and directions. Select the available groups and species or request all
explicitly. The study uses the relationship gene ID in its recorded namespace, or the
annotation gene ID when the relationship source defines the annotation
namespace and the researcher declares it. Both columns appear in the output
lineage. Multiple directions
deduplicate at gene level within each species and group. Original Louvain and
confirmed refined groupings use the same input contract. Macro-cCRE results
without homology analysis require pairing with homology evidence enabled.
Pairing and enrichment can also be requested in one task. Preparation uses the
selected landscape and pairing parameters to offer actual groups and species
and bind GO resources before the Run. If group identities first become
available in a new publication, continue from that exact accepted result.
Explicit selections of all available groups or species also work.

## Method and delivery

GOATOOLS performs classic two-sided Fisher exact tests with native parent
propagation. The defaults are BP, Benjamini–Hochberg correction, and significance
at adjusted P ≤ 0.05. Select MF, CC, or a listed combination of namespaces.
Each group and namespace has a separate BH family over its complete native
tested set. Equal study and population ratios are included in GOATOOLS'
`p` direction and are labeled `depleted_or_equal` in the table.

Download the complete tested-term table, original input and mapping records,
effective study and background tables, and exact term-to-gene memberships.
The metrics file has parameters, resource releases, coverage, lineage, and
software versions. The dot plot shows up to 20 positively enriched significant
terms by default. Adjusted P is the default ranking metric. Raw P and fold
enrichment are available display metrics. The cross-group heatmap aligns the
union of displayed terms by exact GO ID. With either P-value metric, blue
shows negative signed −log₁₀(P) for depletion, red shows positive signed
−log₁₀(P) for enrichment, and equal ratios are centered at zero. Fold
enrichment uses the same directions with its center at one. Plus and minus
signs mark significance. A circle marks an evaluated non-significant term.
A gray cell with a dash marks an unevaluated term.
Download figures as PNG or PDF. Result-scoped edits to ranking or the number
of terms regenerate figures from the accepted table and reuse its exact
scientific files. Edits to the scientific settings execute GOATOOLS for the
revised Revision. Species-specific P-values describe separate
tests and provide no direct test of a difference between species.

## Installation and resource supplementation

Install `goatools==1.6.9` via the pinned [backend runtime requirements](../../requirements/backend-runtime.txt).
Use the configured ScientificResourceLibrary and the ordinary native execution
settings in the [native execution guide](native-execution.md).

The library accepts an OBO ontology, NCBI gene2go (with explicit taxonomy ID),
and optional NCBI gene_info for Entrez, Ensembl, and symbol conversion. Operators
can also install positive gene-level `gene_id<TAB>go_id` TSVs or
`source_id<TAB>target_id` mapping TSVs with declared namespaces. Plain and gzip
files are supported. Use a stable snapshot or a species-specific extract with
the exact original release, retrieval date, and source metadata recorded.
For NCBI releases, use GOATOOLS' native reader to exclude NOT and ND associations.
Unknown or obsolete terms and recognized alternate IDs are counted in the
coverage report. Protein-level annotation resources require an upstream
gene-level association and identity projection.

Use `agent.tools.data.go_resources.descriptor` with the applicable library
kind (`go_ontology`, `go_annotation`, or `go_gene_mapping`), file path,
official source URL and release, retrieval date, and relevant taxon and
identifier metadata. Pass the descriptor to `ScientificResourceLibrary.install`
with the existing label, version, provenance and usage fields. The library can
own an immutable copy. Researchers can add an OBO, gene2go file, or mapping
file through the pending reference upload in AI Research. The upload is bound
to its exact captured requirement and SHA-256. The experimental input remains
in the Session workspace.

[GO Consortium ontology](https://geneontology.org/docs/download-ontology/) ·
[GO Consortium annotation sources](https://geneontology.org/docs/download-go-annotations/) ·
[GOATOOLS 1.6.9](https://pypi.org/project/goatools/1.6.9/)

## Native Functions

Select package `goatools` and
`goea.go_enrichment_ns.GOEnrichmentStudyNS.run_study`. Construct the
`GOEnrichmentStudyNS` receiver from the selected installed ontology and
annotation, enter the exact population gene IDs, and supply `study_ids`.
Use JSON integers for NCBI GeneIDs in this native API. Omitted constructor
options retain the native defaults. For the AI Research correction setting,
specify `{"methods":["fdr_bh"]}` in the constructor options. The accepted
native output archive contains the native result records, term metadata, and
study and population memberships. The structured execution uses no Provider.
