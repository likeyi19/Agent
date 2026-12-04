# DNA variant effects with EpiZoo

Use `score_dna_variants` in AI Research with a measured reference scATAC H5AD or a compatible accepted matrix Revision. Select the official pretrained human or mouse model, an accepted ordinary EpiZoo fine-tune, or an accepted post-trained EpiZooX model with a single genomic vocabulary. The selected model supplies its ordered accessibility decoder. Joint EpiZooX vocabularies contain species-dependent genomic memberships and require separate scientific mapping.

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
