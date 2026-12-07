# Scientific storage on the production host

The deployment uses `/home/likeyi/program/agent-data/` outside Git.

| Directory | Contents |
| --- | --- |
| `acceptance/` | Milestone reports, scientific design decisions and compact verification records |
| `config/` | Manual operator JSON and the service start and stop scripts |
| `datasets/` | Reusable 10x PBMC and EpiZoo inputs, grouped by study and species |
| `resources/` | ScientificResourceLibrary, model weights, reference data, indexes and native runtimes |
| `tmp/` | Private disposable files and caches, mode 0700 |
| `workspaces/researcher-manual/` | Production Sessions, Run state, accepted results, uploads, service log and PID |

The dataset inventory is in `datasets/DATASETS.txt`. It includes PBMC500 and
PBMC1k under `10x/` and Fang2021, BICCN, zebrafish and macaque under
`epizoo/`. Select scientific inputs through the normal Web upload and binding
flow. Researcher-held benchmark inputs can be uploaded directly from the client.

`resources/library` is the shared ScientificResourceLibrary. Its index binds each
resource to its exact files in `models/`, `databases/`, `references/`,
`indexes/` or `runtimes/`. Managed imports use the scientific category for
each component. The native JASPAR-to-MEME conversion is stored with the motif
references under `references/motifs/meme-format/`. Native executables and
method-specific ancillary files also resolve through the existing runtime
configuration. `resources/RESOURCES.txt` describes those locations.

Start and stop the service with the manual scripts. The launcher activates the
`agent` Conda environment and selects the private manual operator configuration.
[Manual service guide](manual-web-testing.md)

## Optional scientific dependencies

| Capability | Additional scientific resources |
| --- | --- |
| H5AD inspection, generic PCA, neighbors, Leiden and UMAP | Existing Python numerical stack and ordinary compatible inputs; no pretrained checkpoint required |
| Human/mouse EpiZoo | Qualified checkpoint plus exact species vocabulary/frequency files and the managed `third_party/epizoo/` backend/runtime |
| Iterative annotation | Managed unified marker reference with approved HGNC vocabulary, native gene annotation and the SnapATAC2 runtime |
| FASTQ preprocessing | Qualified Chromap binary/index, matching reference and explicit assay/library/barcode declarations |
| QC and feature matrices | Method-appropriate qualified references, exact scientific inputs and the pinned BEDTools runtime where required |
| Species adaptation | Explicit source/SEAM bundles, backend configuration, target genome/features and method-specific mapping resources |
| Differential accessibility | Explicit qualified edgeR runtime and the repository-controlled R scripts |

The [annotation guide](cell-type-annotation.md) documents the managed unified
marker database, companion HGNC vocabulary, and reproducible registration. The
shared library owns one registered set of pinned files. Annotation Runs record
the bound resource and verified file identities. CellMarker 3 has a separate
registered database for its evidence functions. The
[ICTA-3A record](../../../agent-data/acceptance/iterative-cell-type-annotation/icta-3a/REPORT.md)
documents the earlier CellMarker index.

AI Research binds human or mouse model resources by their installed
`representation_model` entry during Preparation. Native Functions uses the
explicitly selected model entry. The standalone EpiZoo qualification helper
can read `AGENT_EPIZOO_CHECKPOINT` and `AGENT_EPIZOO_RESOURCES_DIR`.
The [backend guide](backends.md) lists the files for each model.


The configured Chromap index root contains human hg38 and mouse mm10 indexes.
Chromap runs from `runtimes/chromap/0.3.2-r518/`. The manual launcher puts
`runtimes/ucsc/kent-483/` on PATH for UCSC liftOver.
The optional macFas5 standalone QC catalog binds a complete normalized feature
BED, the reference assembly, primary-contig scope, transcript annotation, TSS
and lineage files under `resources/references/`.

Record new scientific qualifications under `acceptance/` and place disposable
development outputs under `tmp/`. Historical records retain original file
locations. [Development guide](operating-and-development.md)
