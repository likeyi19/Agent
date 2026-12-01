# EpiAgent backend snapshot

This code-only snapshot is EpiAgent 0.0.3 at upstream commit
`9c4b7902537b14871bdb13d2fad43bff9974310a` from
https://github.com/xy-chen16/EpiAgent. The independent research checkout was clean.
`SOURCE.json` records the exact upstream Git blobs and source/vendored SHA-256
identities. The training module includes the step-budget, optimizer memory and
update-accounting changes recorded in the manifest. The RDI trainer records model and classifier AMP outcomes separately. The
Dataset module documents native sampling defaults and preserves the RDI caller's
signal matrix. The RDI matching utility uses the supplied batch column, keeps
original cell IDs and records both cells in each simulated row. Pair indices use the same
LabelEncoder mapping as the model while matching retains native batch traversal.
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
