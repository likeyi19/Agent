# EpiAgent backend snapshot

This code-only snapshot is EpiAgent 0.0.3 at upstream commit
`9c4b7902537b14871bdb13d2fad43bff9974310a` from
https://github.com/xy-chen16/EpiAgent. The independent research checkout was clean.
`SOURCE.json` records the exact upstream Git blobs and source/vendored SHA-256
identities. The training module includes the step-budget, fused AdamW and
update-accounting changes recorded in the manifest. AdamW moments stay on
the training device. The RDI trainer records model and classifier AMP outcomes separately. The
Dataset module documents native sampling defaults and preserves the RDI caller's
signal matrix. The RDI matching utility uses the supplied batch column, keeps
original cell IDs and records both cells in each simulated row. Pair indices use the same
mapping as the model (the supplied batch index or a newly fitted LabelEncoder)
while matching retains native batch traversal.
The original MIT license, README and build/package metadata are retained.

In `setup.py`, `faiss-cpu` supplies the existing
`faiss` import, and `torch-geometric>=2.6.1` declares the existing model import.
PyTorch, FlashAttention, Transformers and the numerical environment need
compatible explicit installation; installing this snapshot does not qualify a new
Agent scientific capability. Use the Agent requirements and deployment guide to
install both managed backends without upgrading an already qualified stack.

Notebooks, examples, research scripts, Git internals, data, model weights and
generated results are excluded. Official EpiAgent-B and EpiAgent-NT weights, their exact feature
frequency resource and class vocabularies are outside Git under
`agent-data/resources/`; their descriptors retain exact source identities.
The full cCRE BED is explicitly byte-identical to the existing canonical human
hg38 cCRE reference; the EpiAgent frequency array is distinct from EpiZoo's and
must not be substituted. No resource is searched through the old research tree.

Agent uses this backend for representation learning, supervised classification, continuous accessibility imputation and human reference data integration. See the [backend guide](../../docs/guides/backends.md) for installation and resource selection.

The managed QDM utility validates input identities, K and embedding norms.
Its optional `return_neighbor_details` attaches ordered reference IDs and the
original FAISS indices, squared L2 distances and cosine similarities to
`uns['epiagent_qdm_neighbors']`. Explicit `cell_type_key=None` retains the
searches for unlabeled references.

The OSP scientific amendment implements the paper's additive PER conditioning
in the shared CLS input path. The OSP class initializes one vector with
PyTorch's standard Embedding initialization, also used by the original cCRE
and rank embeddings. The paper describes a learnable vector without specifying
its initialization. OSP retains the original vocabulary and decoder width.
The matched Dataset carries a per-row flag, preserves source and target cell
identities and keeps its continuous target signal on the original feature axis.
The trainer retains native AdamW, Noam, AMP, CCA, MSE and weighted focal loss,
records exact iterations and losses, and saves both parameter sets. The native
signal inference routine accepts conditioned batches. Query evaluation
implements the fitted mean regression, direction and Euclidean transport
comparisons in [Figure 3 and Methods](https://doi.org/10.1038/s41592-025-02822-z).

OSP stratified OT requires a stimulated target for each resting type. Extra stimulated types remain reconstruction samples. The shared inference functions support both conditioned response decoding and observed unconditioned states.

The local `pt_response_metrics` extension evaluates fixed PT population means
on a common ordered decoder axis. It uses measured-only DA scores, reports
Pearson correlations and records the actual denominators for each direction.
The application follows the PT demonstration's Scanpy Wilcoxon comparison,
ranking by adjusted p-value and selecting directions by log fold change.
Explicit signed score vectors remain supported for direct calls. [Published PT benchmark](https://doi.org/10.1038/s41592-025-02822-z).

The managed PT amendment uses an independent gene embedding followed by weighted SGConv and LayerNorm. It adds the resulting vector to the existing CLS for each conditioned example, as described in the published method. The notebook and original class used a replacement token. Gene indices now travel separately from canonical cCRE tokens. The newly initialized linear decoder predicts continuous TF-IDF on the frozen training axis. Its width is independent of the token embedding table. The state dictionary includes the directed graph and its weights. The accepted model publication also carries gene order, role assignments and decoder feature order.

The PT Dataset uses the source sentence and the matched target's accessible cCREs and TF-IDF signal. Random source truncation samples without replacement. The shared native UFE trainer applies the PT model's CCA and MSE objectives and observes actual optimizer updates. Cosine EMD is shared with OSP. The graph uses the notebook's Jaccard threshold and weighted incoming neighbors. See the [official PT notebook](https://github.com/xy-chen16/EpiAgent/blob/9c4b7902537b14871bdb13d2fad43bff9974310a/demo/Fine-tuning%20EpiAgent%20for%20perturbation%20prediction.ipynb).
