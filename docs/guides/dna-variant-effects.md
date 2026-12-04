# DNA variant effects with EpiZoo

Use `score_dna_variants` in AI Research with a measured reference scATAC H5AD or a compatible accepted matrix Revision. Select official pretrained human or mouse EpiZoo, an accepted ordinary EpiZoo fine-tune, an accepted EpiZooCancer model, or an accepted post-trained EpiZooX model with a single genomic vocabulary. The selected model supplies its ordered accessibility decoder. Joint EpiZooX vocabularies contain species-dependent genomic memberships and require separate scientific mapping.

## Variants and reference populations

- Genomic records use `chrom`, 1-based `pos`, `ref` and `alt`. Inline records may use a zero-based half-open, one-base `start` and `end` interval instead of `pos`. The genome, dataset and model must agree on assembly. Usable VCF reference and assembly declarations constrain the qualified genome selection. When the header makes no usable declaration, use the specified or selected reference. Exact contig names take precedence and unambiguous aliases are resolved against the selected FASTA. Results retain the input contig, resolved reference contig and original decoder cCRE identity.
- Upload VCF, including BGZF VCF, or a headered TSV or CSV with CHROM, POS, REF and ALT columns and an optional ID. Each VCF ALT gets a separate input ordinal. Every valid variant–cCRE overlap gets its own match. REF mismatches, unsupported alleles, and absent decoder overlaps are recorded with reasons.
- Direct records use `ccre`, `ref_sequence` and `alt_sequence`. Use the exact cCRE name in the model vocabulary. This route asks for no reference FASTA. Genomic validation covers SNVs, while sequence-pair scoring accepts native SEAM-compatible DNA pairs.
- Select all cells, choose independent populations from an actual observation field, or explicitly pool multiple observed groups. Population labels control cell selection. Each independent group selects its own sensitive cells.

Inline requests may use a JSON object with a `variants` list. For example, a single genomic record can use `{"chrom":"chr1","pos":1319025,"ref":"C","alt":"A"}` with a human hg38 model and reference. A genomic cCRE name such as `chr1:1318983-1319383` uses zero-based half-open coordinates.

## Native scores

EpiZoo encodes REF and ALT with SEAM, adds the ALT-minus-REF embedding to each individual cell embedding, and decodes reference and perturbed accessibility over the complete model decoder. For each cell, `point` is the local log₂ fold change, `window` sums absolute log₂ fold changes over nearby decoder indices, and `global` is the L2 norm across the decoder. The index window covers up to ten decoder features on each side by default.

The top `min(top_k, population_size)` cells by global score define the signed mean local log₂ fold change. The native score is its absolute magnitude. Directional LoA is the negative of the signed mean and is positive for decreasing predicted accessibility. Rankings descend by directional LoA within each population and retain accessibility increases. The legacy native prediction key `loa` contains raw ALT-minus-REF predicted accessibility differences. Defaults include `top_k=200`, `eps=1e-6`, SEAM `max_length=512` and native CUDA AMP.

## Result files

- `variant-effects.tsv.gz` holds ranked variant–cCRE rows per population, decoder index, model identity, cell counts, magnitude, sign and directional LoA. `variant-evidence.json` holds exact sequence pairs, effective SEAM encoding coverage and unscored records. It reports known alteration spans, unknown token coverage, truncation and whether REF and ALT gave identical token IDs and masks. Identical effective inputs cannot distinguish the alteration. With represented input, a zero effect is a model prediction.
- `cell-effects.h5` stores ordered `cell_id`, population membership at `populations/<index>/cell_indices`, and compact per-match `point`, `window`, `global`, sequence delta and sensitive-cell index arrays. All cell indices reference the same ordered axis. An existing compatible `X_umap` accompanies the cell effects when available.
- Enable `return_predictions` to publish `predictions.h5` with one reference matrix and one alternative matrix per match. Decoder columns follow the selected model vocabulary.
- Result figures show the sequence difference, directional LoA ranking, signed group comparison, genomic directional LoA and cell effects. Edit `figure_match` or `figure_limit` from the result to redraw from saved evidence.

Native Functions can call `epizoo.data.variants.prepare_variants` and `epizoo.inference.mutations.score_mutations_loa` directly. Supply the selected native EpiZoo and SEAM objects, a native cell DataLoader over ordered sentence inputs, sequence pairs, and zero-based decoder indices. The single-mutation native API and individual mutation primitives are also available. Native Functions runs through the same isolated execution and result publication owners with zero Provider calls.
## EpiZooCancer model context

Select an accepted EpiZooCancer checkpoint in `score_dna_variants`.
The observations in the cancer field, or a shared trained label you
explicitly declare, supply each cell's cancer embedding index from the
checkpoint's mapping. `group_column` and `groups` independently define
the analysis populations used for sensitive-cell selection. The accepted
result records both bindings and the ordered cancer indices in
`cell-effects.h5`.

For a zero-shot comparison, run the same operation with official pretrained
EpiZoo and the same cells, population grouping, variants, genome, SEAM
resource and sampling parameters. The two outputs retain their own model
identities. Existing LoA figures and figure-only edits use the same
accepted scoring evidence.

## Somatic mutation tables

`score_dna_variants` also recognizes GDC-style MAF, including gzip streams and
leading comments. It takes `Chromosome`, `Start_Position`, `End_Position`,
`Reference_Allele` and `Tumor_Seq_Allele2`, and retains the source row,
`NCBI_Build`, `Tumor_Sample_Barcode`, `Variant_Classification` and observed
cancer or project field when present. For a file whose project is declared in a
separate GDC manifest, supply that exact value as `maf_cancer_type`. The original
MAF interval is converted from one-based inclusive to zero-based half-open
coordinates for the model vocabulary intersection. Reference bases are checked
against the selected FASTA. MAF insertions and deletions use the recovered
interval replacement convention and require an edit contained in the matched
cCRE. Reference mismatches, unsupported alleles and invalid matches remain in
the unscored evidence.

Every MAF observation is evaluated independently by default. Set
`maf_deduplication=true` to recover the TCGA notebook's selection of IGR, Intron,
5′/3′ UTR and 5′/3′ Flank observations, followed by deduplication within cancer
and classification on interval and alleles. The representative retains duplicate
source record numbers, and the unscored evidence retains each duplicate's
sample and original identity. Cancer labels come from the table or the
explicit file-level declaration.

## Variant prioritization and driver enrichment

Use `analyze_variant_prioritization` with an accepted result from
`score_dna_variants`. Bind a second accepted result for a paired comparison.
The operation uses the complete saved directional LoA scores for each selected
reference population. It selects every score at or above the linear
(1 − `top_fraction`) quantile, including threshold ties. The default fraction is
0.025. An optional mutation cancer selection uses the recorded MAF labels.
`stratify_mutation_cancer` computes separate thresholds within those labels.
Reference-cell population and mutation-source cancer are independent.

For gene assignment, set `gene_assignment=nearest` or select a compatible
`gene_annotation_id`. The recovered method uses PyRanges 0.1.4 and unstranded
GENCODE gene bodies for protein-coding genes and lncRNAs. For human references it
uses chr1–22, chrX and chrY. The historical notebook passed the raw GTF start
and end to PyRanges. The native interface offers standard GTF conversion as an
explicit alternative. The table retains PyRanges' chosen gene, native distance
and all alternatives at that distance. Assignment is positional evidence.
The original GENCODE v49 basic CHR release is available from the official
release page. [GENCODE human release 49](https://www.gencodegenes.org/human/release_49)

`analyze_driver_gene_enrichment` uses accepted scoring results and compatible
gene annotation and COSMIC Cancer Gene Census releases. The Scientific Resource
Library accepts an exact, locally licensed Census TSV or gzipped TSV as
`cosmic_gene_census`, with version, species, assembly and file checksum.
Tier 1 membership uses the release's Tier and Gene Symbol fields. The notebook's
six explicit symbol updates apply to the v103 and GENCODE v49 pairing. The
two-sided SciPy Fisher test counts high-impact and remaining evaluated
mutation–cCRE rows by Tier 1 membership. Unmapped rows remain in their
respective non-Tier 1 cells of the contingency table. Undefined and infinite
odds ratios retain their native meaning. [COSMIC v103 Cancer Gene Census](https://cancer.sanger.ac.uk/cosmic/download/cosmic/v103/cancergenecensus)

The prioritization TSV preserves every evaluated row, threshold, high-impact
membership and available assignment. The candidate TSV identifies gene sets by
result and population, with an optional mutation-cancer stratum and Tier 1
membership when available. Pairwise membership explicitly distinguishes
unevaluated rows from evaluated rows below the threshold. The comparison
records matching reference cells, evaluated universes, model vocabulary,
genome, SEAM and scoring settings. When either result lacks evaluation of a
population or the evaluated variant universes differ, the comparison preserves
both observed candidate sets and the supported overlap. A blank counterpart
membership represents incomplete evidence. Model-exclusive counts and
percentages remain undefined without complete paired variant coverage.
Complete pairs retain the distinct-gene counts and the original percentage of
high-impact Tier 1 mutation hits assigned to result-specific genes, using all
high-impact Tier 1 hits in that result as the denominator. Candidate sets can
be reused directly through the published gene IDs, symbols and selection columns.

Figures display the accepted thresholds, comparative LoA, candidate proportions,
and applicable COSMIC statistics. The enrichment comparison plots the original
Tier 1 hit percentage. The driver-gene score figure uses the
notebook's sum over high-impact driver mutation hits per gene. Changes to
`figure_limit` reuse the scientific files byte for byte.
