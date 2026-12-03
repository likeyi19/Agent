# GWAS enrichment

`analyze_gwas_enrichment` in AI Research measures whether original genomic intervals overlap trait-associated loci more often than equal-size random sets from a reference population. It follows the interval-count method in EpiZoo Figure 4l. Catalog inputs are curated association sites, not independently revalidated molecular SNP types. The method does not infer causal variants or genes, correct for LD or genomic covariates, or establish a disease mechanism.

## Scientific inputs

- **Independent inputs:** supply target and reference BED or headered interval files and either a single-base interval table, position table or VCF, or selected Catalog traits. Specify species and assembly. A plain `POS` table needs an explicit coordinate convention; BED and VCF have native zero- and one-based conventions respectively. Set group columns in `input_options`.
- **Accepted landscapes:** select an original or refined landscape and build each Cluster → Category → conditional Species combination through Add, Remove and Finish. Shared populations initially take no species; the selected compatible GWAS source determines their genomic projection. Both original and refined landscapes default to the exact original vocabulary for that species. Joint tokens and gene support are not genomic interval counts.
- **Association resources:** preparation uses the declared species and assemblies of the selected populations, including standalone targets. A compatible supplied association file covers its declared scopes. For remaining scopes, Agent binds an applicable installed release or offers a choice when several apply. If none applies, it requests association coordinates for those scopes. A shared population can use any of its projections covered by a selected resource. An explicitly selected incompatible release produces a diagnostic.
- **Coordinate conversion:** provide the exact installed `liftover_chain` for same-species assembly conversion. Native UCSC liftOver retains only unambiguous one-base mappings and saves failed mappings. No cross-species conversion is offered.
- **Catalog traits:** choose exact annotations or include descendants from the fixed EFO `is_a` hierarchy. Online descendant counts may differ. The picker reports distinct mapped loci for the chosen scope and P-value filter, not a sum of child counts. `association_p_max` is inclusive and applies at the association level before locus deduplication. There is no default cutoff.
- **Explicit combinations:** `population_pools` and `trait_unions` map labels to exact selected identities or unique labels. Pools share one background and coordinate space; unions share one coordinate space. Other selections remain independent.

## Install an offline Catalog index

Use the full dated NHGRI-EBI ontology-annotated association ZIP, official main trait mapping, and matching EFO OBO. Verify the archive hash and complete row count. `python -m agent.tools.analysis.gwas_catalog_build <spec.json> <index.sqlite> --library <library-root>` builds a read-only index and installs it through `ScientificResourceLibrary`. Provide `paths` (`associations`, `trait_mapping`, `ontology`) and `release` (`release`, `archive_date`, `assembly`, `ontology_version`, `urls`, `acquired_on`, `association_archive_sha256`, `expected_association_rows`). Keep the data release date distinct from the archive directory date.

Search, selection and locus extraction run locally. The builder converts the Catalog’s one-based curated placement to a single-base, zero-based half-open interval. Missing, malformed or ambiguous placements, explicit compound associations and clearly identified non-SNP records stay in the index with their exclusion reasons. An unknown molecular class or missing rsID does not by itself exclude a usable mapped site. The index retains every original association and the official main trait relationships.

Completeness means processing the full official release, not molecular reclassification. The builder needs no external variant database or per-rsID lookup. Build a fresh index; do not promote historical partial indexes. Accepted publications remain readable and replot from their own saved science.

## Statistics and delivery

Each comparison counts `N` reference intervals, `K` overlapping reference intervals, `n` target intervals and `O` overlapping target intervals. Native bedtools counts each original interval once, even if multiple loci overlap it. NumPy samples `Hypergeometric(K, N−K, n)` using 1,000 draws by default with a stable test-specific stream derived from the seed (default 0). The sampled mean is the expected overlap, `FE = O / mean(draws)`, and the upper-tail empirical P is `(1 + count(draw ≥ O)) / (1 + B)`. Statsmodels applies BH to the valid tests in the run.

Downloads include original members, mapped loci, association records and processing reasons, overlap pairs, all random counts, statistics and the BH family. Figures are available in PNG and PDF. Changing figure significance or page reuses the saved science. Native Functions exposes the individual native primitives, not the composite research operation.

## Acceptance scope

The researcher independently accepted FMI-4B2-B3, including the complete
Catalog index and the final species-agnostic resource binding correction.
Verification covered independent recomputation on the original and refined
cCRE landscapes, Firefox selection and downloads, figure-only reuse and a
read-only follow-up. The final targeted Web check exercised the installed
Catalog for a human fixture and researcher-supplied loci for a macaque fixture.
The [final acceptance report](../../../agent-data/acceptance/foundation-model-integration/fmi-4b2-b3/r2/REPORT.md)
records the resource identity, scientific scope and regression results.
