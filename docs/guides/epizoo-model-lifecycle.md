# EpiZoo model lifecycle

## Reuse a model independently

Select a saved model or attach its weights. The exported `training.json`
can supply the architecture, scientific identities and preprocessing hashes.
Keep it with the weights when sharing a model. Files can be renamed.
When using weights alone, supply any settings that differ from native
defaults and cannot be inferred from tensors, such as `num_attention_heads`,
`moe_top_k` and `use_flash_attn` for cell inference. Supply class or cancer
labels in the exact model order when applicable.

For EpiZooX, include the ordered vocabulary and the document frequencies
and corpus size to reproduce training-time ranking. Joint models also need
the shared membership table and the input axis for the selected species.
An official anchor uses its original input BED and retained-feature filter.
Initialized mapped models require the target mapping for mapped-only inference.

## Human EpiZooCancer

Select `fine_tune_foundation_model` with `model_type=epizoo_cancer` and a
measured human hg38 scATAC H5AD. Choose its observed cancer-type field and
one or more observed values. The model uses the official EpiZoo checkpoint,
human document frequencies, ordered feature filter and native cell sentences.
EpiZoo's native trainer freezes sequence embeddings and trains signal
reconstruction and cell-cCRE alignment. The original code applies both 10%
element-wise dropout and a 10% whole-vector mask to the cancer embedding
during training. Inference uses the complete learned vector.

Agent defaults to 1,000 iterations, batch size 4, learning rate 0.00005,
sequence length 8,192 and up to 200 warm-up iterations. These settings are
for an Agent training run. Notebook 06 demonstrates the workflow with 500
iterations. The original research script used a much larger training budget.
Training defaults to CUDA, with native GPU attention and AMP. The device
needs memory for the full model, gradients and AdamW state. Select `cpu`
explicitly to run on the CPU. The RTX 4090 qualification completed forward
and backward passes and exhausted CUDA memory at the first full-parameter
AdamW update. Explicit CPU training completed two updates. A separate Native
Functions CUDA run with SR and LoRA completed seven updates.

The publication includes the checkpoint, exact label-to-index mapping,
model configuration, cell counts, native losses, training figure and
completed-iteration, optimizer-update and AMP-skip counts. Continued training
from a selected accepted EpiZooCancer model inherits the label mapping and
starts a fresh optimizer. Select any observed subset of its trained labels.

Select the accepted checkpoint in `extract_cell_embeddings` or
`score_dna_variants`. Use the observed cancer field or explicitly declare
one trained cancer label for the selected reference cells. Embedding H5ADs
retain ordered cells and the corresponding cancer embedding indices.
Select ordinary pretrained EpiZoo to score zero-shot without a cancer model.

## EpiZooX target-species models

Use `initialize_epizoo_species_model` with an ordered BED or a genomic feature matrix, a target genome assembly, the official pretrained EpiZoo checkpoint and pretrained SEAM. Genome and reference resources come from the scientific resource library. Select the transfer strategy explicitly. Mapped transfer also requires the reference branch (human or mouse) and a target-to-reference liftOver chain. The correspondence table records zero-based target and retained reference indices. De novo transfer initializes target identity and decoder rows using the native transfer function. Both strategies retain native SEAM sequence representations and perform zero optimizer updates.

Use `extract_cell_embeddings` with a mapped initialized model for zero-shot inference. It filters ranked accessibility tokens by the inherited target rows before native sequence sampling. A cell with zero informative features retains its position and receives a count of zero in the output. A model with no mapped identities needs post-training before embedding extraction.

Use `posttrain_epizoo_model` with an accepted initialization or previous post-training publication. It prepares the input against the parent's vocabulary, runs native SR and CCA training with frozen sequence embeddings, and publishes the checkpoint, corpus document frequencies, native loss history and training figure. Continued training loads the selected model and starts a new optimizer. Document frequencies and corpus size follow the model unless refitting is explicitly selected. Measurements must agree with the selected matrices.

After training, `extract_cell_embeddings` uses the entire target vocabulary and publishes an ordered H5AD with the cell embedding at `obsm['X_epizoo']`. Shared matrix preparation handles matching features, lossless reordering, fragment-backed counting, and peak overlap projection. Mapping coverage and loss curves describe the executed technical workflow. Biological performance requires independent evaluation.

The library's `install_genome` accepts a FASTA and FAI. Use `install_seam(checkpoint, **metadata)` for pretrained SEAM and `install_chain(chain_path, input_genome, destination_genome, **metadata)` with the selected genome entries for mapped transfer. Supply the usual label, version, provenance and usage. The library computes file identities.

The post-training defaults are 1,000 iterations, learning rate 0.00005, 200 warm-up iterations, batch size 1, maximum sequence length 8,192, CCA alpha 1 and seed 0. An explicit iteration budget uses one fifth of its steps for warm-up unless a warm-up value is supplied. The loss log distinguishes signal reconstruction and CCA. Successful optimizer updates and AMP skips are recorded separately from completed iterations.

When Preparation asks for a missing reusable genome or liftOver chain, upload the file from that question. The application derives the FAI for a plain FASTA and verifies a chain against its source and destination chromosome sizes. It registers the reference in the shared library and binds its returned identity to the pending step. A mapped request keeps its reference branch while waiting for the chain. Selecting “Switch to de novo transfer” clears the branch and chain on that step.

The native mapping observation records lifted targets and overlap lengths for the selected correspondences. Post-training records the source, measurement, preparation and cell count for each training dataset. A training run with zero successful updates retains the parent's model state.

## Two-species joint models and cell analysis

Use `initialize_epizoo_joint_model` with the complete official human or mouse branch, or select an accepted post-trained single-species EpiZooX model as the anchor. Supply the partner species, genome and ordered BED or measured peak matrix. Preparation binds the partner-to-anchor liftOver chain and partner SEAM reference. The native largest-overlap map can be empty. Several partner intervals can share one anchor token. The model publishes both original BEDs, the ordered joint-token membership table including original indices and coordinates, the correspondence and overlap evidence. Each interval uses its own role's genome assembly. The official anchor retains its complete preprocessing axis and filter.

For joint `posttrain_epizoo_model`, supply measured populations for both roles. Each dataset retains its observed measurement, species and assembly when available. A shared measurement declaration fills missing values among the additional anchor or partner datasets. The publication records the preparation route and effective measurement for each dataset, including native fragment counts. Native TF-IDF and ranking run within each species before the native joint dataset maps local tokens. An official anchor inherits its original DF and corpus size. An adapted anchor inherits its model-bound preprocessing. The partner initially uses the selected training cells. Continued training inherits both sets of document frequencies unless recomputation is requested. The native trainer uses the same SR and CCA defaults as single-species training. The initial joint model needs a successful training update before inference.

Use `extract_cell_embeddings` once per population or supply compatible embedding H5ADs. In each H5AD, `uns/representation` identifies the joint vocabulary, dataset role, species, assembly, checkpoint SHA-256 and joint membership SHA-256. Both populations must share model weights and the ordered token space. Older results can identify that space by their common parent model manifest. The output preserves the original observation table and cell order. `compare_cross_species_cells` takes the anchor and partner embedding results, preserves raw `X_epizoo`, and can publish `X_epizoo_harmony` using species as the Harmony batch. The default keeps raw embeddings. Select `representation=harmony` or `both` for adjustment. Set `project=true` to fit one UMAP per requested representation and share it across label and species colorings. Projecting both also publishes side-by-side views with shared legends. The saved coordinates are `X_umap_raw` and `X_umap_harmony` for the requested representations. A researcher may select observation fields for coloring. Harmony alignment alone cannot establish a conserved cell identity.

Use `transfer_cross_species_cell_labels` with a reference label column and the desired direction, including both directions. Each species' raw embeddings are mean-centered separately and L2-normalized. Faiss returns exact inner-product neighbors. Majority voting uses up to 20 labeled references by default. Each direction reports the total reference population, usable labeled references, query count and effective K. Within the returned neighbors, ties in vote count follow the closest supporter, with equal similarities ordered by original reference row. The output contains cell identities, predictions, vote agreement and ranked cosine similarities. Reference labels for the reverse direction do not trigger evaluation.

To evaluate, select the joint output in `evaluate_cell_predictions` with `evaluation=classification`, `prediction_label=epizoo_prediction`, `query_role=partner` for anchor-to-partner transfer (or `anchor` for the reverse), and the original query annotation as `reference_label`. The denominator covers query rows with usable annotations. The result includes coverage, accuracy, macro-F1, per-class counts and confusion figures. An optional `label_correspondence` maps predicted names to reference names for this direction. The saved votes retain the original labels.

## Joint cCRE regulatory analysis

Select an accepted **post-trained joint EpiZooX** model in AI Research. Ask for
the complete regulatory-element identity embeddings. The operation
`extract_ccre_embeddings` memory-maps the CPU checkpoint and reads
`ccre_emb.weight` at the configured cCRE offset. The H5AD observations are
joint cCRE tokens. The identity matrix is in `obsm['X_ccre_identity']`, with
`uns['entity_type'] = 'ccre_token'`. `joint-members.tsv.gz` retains the
original genomic members, including multiple partner members of a shared
token. `anchor.bed` and `vocabulary.bed` retain both effective original
vocabularies in their own assemblies.

Use that accepted result with `analyze_ccre_evolution`. Scanpy builds a sparse
neighbor graph directly on the identity vectors, using its exact small-input
backend or scalable PyNNDescent path. The default neighborhood size is 15
with Euclidean distance. Native Scanpy vtraag Louvain uses resolution 1.0.
UMAP uses the same graph, with two dimensions and seed 0 by default. The
landscape H5AD preserves graph, coordinates and cluster assignments. The
species-specific member tables join each joint cluster to original coordinates.
Cluster composition counts each joint token once. The result parameter editor
can change neighborhood size, metric, Louvain resolution, seed and UMAP
dimensions. Shared and species-specific
categories describe the accepted coordinate mapping.

Request promoter analysis to prepare matching GTF or GFF resources for both
assemblies. Transcript starts use the first transcribed base on each strand.
For a zero-based TSS at `p`, the upstream region is
`[max(0, p-2500), p)` on the plus strand and `[p+1, p+2501)` on the
minus strand. A member midpoint is `floor((start+end)/2)` on its own
zero-based, half-open interval. A shared token is promoter-proximal when any
original member overlaps a promoter by midpoint. Download the member-level
intersections alongside the fraction of shared tokens and the fraction of all
tokens in each cluster. The first fraction is undefined for clusters with no
shared tokens.

Use `identify_macro_ccres` with an accepted landscape. Choose actual clusters
from their token composition, or request every cluster. Each selected cluster
and direction is independent. The default uses anchor-specific queries and
partner-specific candidates. FAISS `IndexFlatIP` searches L2-normalized identity
vectors exhaustively. It returns up to five candidates per query by default.
A cluster without both species-specific populations contributes no pairs.
The seeded random background has the same query tokens, candidate pool and
effective K. It samples without replacement per query and allows reuse between
queries. Both pair tables preserve directions, ranks, scores and original
genomic identities.

Request nearest-gene evidence to use native `bedtools closest -d -t all`. All
tied nearest annotated TSSs on the same contig are retained with gene IDs,
names when available, strand, coordinate and unsigned base-to-base distance.
Gene-only annotations supply their annotated start when transcript features
are unavailable. Positional proximity provides a candidate gene association.
For assembly-bound annotations, exact contig names take precedence over unique
`chr` prefix and mitochondrial naming aliases.

Request gene homology enrichment to add a versioned relationship table.
Library selection binds both species. If Preparation asks for an annotation or
relationship file, upload it from the pending question. The table may be plain
or gzipped UTF-8 TSV with metadata comment lines `# species_a=...`,
`# namespace_a=...`, `# species_b=...`, `# namespace_b=...`,
`# version=...`, and `# source=...`. Use scientific names for the species.
The header is `gene_a<TAB>gene_b`. Supported identifier namespaces are
`ensembl_gene`, `ncbi_gene` and `annotation_gene` for exact annotation IDs.
Ensembl stable IDs omit the numeric version suffix. NCBI IDs come from
`GeneID` cross-references. An optional third `record_type` column accepts
`relationship`, `map_a` or `map_b`. Mapping rows convert the exact
annotation ID in the first column into the corresponding relationship-table
ID in the second column for that species. Multiple relationship or mapping
rows can share IDs.

A pair with any supported relationship among tied nearest genes counts as
supported. Otherwise both ends need fully identifiable nearest genes to
count as having no recorded relationship. The Fisher table compares these two
resolved classes for embedding and random pairs, using
`scipy.stats.fisher_exact(..., alternative='greater')`. The metrics report
unresolved counts, both denominators, odds ratio and P-value. Identifiers
can persist across annotation versions, and different releases can omit old
relationships. Shared cCRE mappings and macro-cCRE enrichment motivate
biological follow-up. Reuse of elements or genes introduces pair dependence.

The export includes the complete per-species member and vocabulary tables,
nearest TSS evidence, homologous candidate gene lists and full pairing tables.
Use accepted cCRE results across turns for reuse. Native Functions exposes its
installed Scanpy graph, Louvain and UMAP functions, FAISS search and
normalization, bedtools closest and intersect, and SciPy's Fisher test.
The three composed cCRE operations are AI Research workflows.

### Reviewing cCRE landscape groups

In AI Research, request a review of an accepted cCRE landscape or ask for
refinement when requesting its analysis. The review describes group
composition, the accepted identity-embedding centroids and RMS radii, weighted
connectivity in the existing sparse graph, and UMAP centroid separation.
Normalized graph weight is the between-group weight divided by the geometric
mean of the two total weighted degrees. The evidence incorporates accepted
promoter summaries when present. For dense comparisons, the review offers
the union of the 60 largest normalized graph weights and the 60 shortest
centroid distances. These ranks bound the evidence supplied to the model.

The proposed mapping can retain every group. Use the structured controls to
accept it, assign different final group names, restore the proposal, or retain
the existing grouping. The controls and their scientific continuation use
the recorded proposal and incur zero further Provider calls. A changed
mapping publishes a new result with the original Louvain labels and UMAP,
the confirmed categorical grouping, updated interval and promoter summaries,
and references to the exact source and original identity-embedding publication.
Successive refinements retain earlier grouping columns. Macro-cCRE analysis
reads the selected publication's grouping and searches the complete candidate
population of each selected group. Its embedding and random comparisons
retain the documented pairing method.

The published candidate-supported homologous-gene tables feed independent
[GO enrichment](gene-ontology-enrichment.md) from original or confirmed
refined groupings. The enrichment step reads selected gene tables and records
their exact macro-cCRE publication and grouping lineage.
