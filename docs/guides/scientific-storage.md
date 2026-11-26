# Scientific storage and the fresh acceptance workspace

The FS-2 deployment uses `/home/likeyi/program/agent-data/` outside Git.
The existing ScientificResourceLibrary remains the shared discovery owner.
FS-3 retires the qualified legacy resource roots and obsolete development
execution trees. Selected byte-preserved final evidence lives under
`acceptance/historical/`; historical accepted records have not been rewritten.
FS-3B groups this evidence by scientific/engineering theme and milestone, removes
the remaining obsolete browser workspaces, and consolidates cleanup reports under
`acceptance/filesystem-cleanup/2026-10-21/`. Its `EVIDENCE.txt` and FS-3B mappings
resolve original recorded paths to retained current bytes; original report paths
remain historical facts.
The independent-project exceptions below retain their original ownership.

| Location | Owner and purpose |
| --- | --- |
| `resources/library/` | The active ScientificResourceLibrary index and installed specifications |
| `resources/models/epizoo/` | Original pretrained EpiZoo and optional SEAM checkpoint bytes |
| `resources/references/` | Exact vocabularies, genomes, annotations, TSS references and reference manifests |
| `resources/indexes/chromap/` | Existing qualified human/mouse native indexes with new manifest bindings |
| `resources/runtimes/` | Relocated pinned Chromap and MAESTRO source/R package closures |
| `datasets/original/` | Acquired biological inputs, including the retained PBMC FASTQs |
| `datasets/derived/` | Selected useful matrices, fragments, prepared features and annotation inputs |
| `workspaces/uat/` | Fresh ordinary ManagedWorkspace; no copied development Sessions or datasets |
| `config/` | Private operator configuration and the UAT launch command |
| `acceptance/` | Compact resource acquisition, qualification and deployment evidence |

`datasets/DATASETS.txt` records each retained dataset's meaning, provenance and
identity. `resources/RESOURCES.txt` records the FS-2 capability dependencies;
`resources/FS3-ADDITIONS.txt` records the optional reference additions and retirement.
These are human documentation; storing a file there grants no input qualification.
Future UAT data must be selected and uploaded through the normal Web interface.
`datasets/FS3-ADDITIONS.txt` documents the additional unique public inputs found
during legacy retirement, with their source and measurement limitations.

## Configuration and launch

The existing `agent` Conda environment holds the reviewed resource locations.
Reactivate it after an operator changes its variables, or use `conda run`.
The private `config/operator-uat.json` selects the new workspace, its upload
directory and the new library. It preserves the existing model profiles and
default profile but has an empty `input_sets` list.

Launch the normal application through the private deployment command:

```bash
/home/likeyi/program/agent-data/config/launch-uat.sh
```

The launcher activates the existing environment and invokes `python -m agent.web`
with the ordinary operator configuration. It introduces no separate admission or
execution route. The fresh workspace is prepared without starting a persistent
Web server or running comprehensive scientific UAT.

The default upload limit is 256 MiB. Larger BAMs or FASTQs require an explicit
operator `upload_max_bytes` decision. The upload owner validates that positive
integer once for configuration and transfer; the browser must represent it exactly.
There is no separate eight-GiB file ceiling. The configured limit, one-MiB streaming
writes, upload concurrency, file-count bound and controlled storage checks remain
independent of native scientific memory reservations and download limits.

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
shared library owns one content-addressed set of files. Annotation Runs record
the bound resource and verified file identities. Earlier CellMarker and MAESTRO
assets remain historical evidence. The
[ICTA-3A record](../../../agent-data/acceptance/iterative-cell-type-annotation/icta-3a/REPORT.md)
documents the earlier CellMarker index.

The EpiZoo owner resolves `AGENT_EPIZOO_CHECKPOINT` and
`AGENT_EPIZOO_RESOURCES_DIR` at scientific consumption. An omitted Python
checkpoint/directory argument means the configured owner location; an explicit
Python argument takes precedence. Missing configuration fails at EpiZoo use,
without an old-directory fallback. Imports and generic PCA remain usable without
these variables. Checkpoint shapes, token order, filtering, inference settings
and scientific algorithms are unchanged.

The other existing operator bindings remain
(retired historical annotation runtime settings),
`AGENT_CHROMAP_{BIN,INDEX_ROOT}`, `AGENT_QC_BEDTOOLS` and
`AGENT_MATRIX_BEDTOOLS`. OS executables and the existing Conda R installation
remain in their qualified installation locations. Relocating that entire
environment is outside this deployment.

Ordinary Web QC uses the configured ScientificResourceLibrary installation and
exact file closure. It needs no separate qualification catalog.
`AGENT_QC_RESOURCE_CATALOG` remains the legacy standalone-owner route outside
a configured library; accepted historical catalog closures retain their meaning.
See the [peak calling guide](macs3-peak-calling.md) for the installation example.

Qualified macaque normalized TSS/QC assets are optional and use the existing
explicit neutral-reference owner/catalog workflow. Shared-library discovery of
generic QC is not implemented. Relocated scope/QC manifests acquire new bound
identities; old accepted fragment/preparation records must not be relabelled to
claim correspondence with them. Future processing establishes its own exact
scope/preparation binding through the ordinary scientific owners.

FS-3C integrates EpiZoo and EpiAgent source as code-only repository snapshots;
see the [backend installation guide](backends.md). Independent research checkouts
are not Agent import dependencies. Their scientific source, data, checkpoint and
Git index/ref bytes remain preserved. FS-3C records one metadata exception: the
independent EpiAgent `.git` container directory's timestamps changed; the cause
is unproven and no timestamps were restored. Their original notebook data paths
retain independent ownership.

Optional EpiAgent assets now live under `resources/models/epiagent/` and
`resources/references/epiagent/`; the model's `resources.json` records exact source
and canonical identities. The full cCRE BED reuses the existing canonical human
reference only after complete byte equality; its separate document-frequency array
is retained unchanged. These assets do not become generic startup dependencies,
a new Registry tool or a new entry in the existing nine-entry scientific library.

## Verification and retention

FS-2 checks relocated source/destination hashes, existing owner qualification,
native runtime compatibility and bounded tests. A small native annotation fixture
is explicitly simulated and establishes relocation behavior only. No new model
training, paid provider calls, biological evaluation or general UAT qualification
is implied.

The maintained M14.2 qualification capability now lives at
[`tests/epizoo_adaptation/qualify_real_backend.py`](../../tests/epizoo_adaptation/qualify_real_backend.py).
It takes an explicit `--epizoo` source directory (normally `third_party/epizoo`) and configured or explicit
checkpoint/resource locations. Its artificial training fixture remains an opt-in
native technical check. It uniquely checks the real pretrained EpiZoo/SEAM and
full native CUDA model path; mocked adaptation tests do not establish that
compatibility. FS-3B preserves the helper byte-for-byte without running training.
FS-3 retires the historical M14.3/M14.7 utilities, six UA3.5 runner/fixture files
and four obsolete two-stage experiment assets after preserving native and cold
recovery evidence and resolving callers. Maintained tests cover the relevant
fresh-process zero-science recovery obligations. Current direct-v4 planning,
production `PlanningScope` and independent scientific checks remain maintained.

Current benchmark evidence readers take an explicit consolidated evidence path.
New benchmark outputs and disposable workspaces belong outside the repository,
in task-owned locations such as `agent-data/scratch/`. The old repository
`evals/` and `outputs/` trees are retired. Source/Session history is never edited
to create authority for a relocated scientific result.

The seven FS-3 external-project exceptions and the loose human FASTA retain their
independent ownership. FS-3C checks complete loose/canonical reference identity and
FASTA/FAI geometry; matching bytes alone do not establish exclusive Agent ownership.
The independent backend/data consumers remain untouched. Separate research projects,
Conda/R installations, shared build directories and personal browser state are
outside Agent cleanup. Exact findings and remaining exceptions are recorded in the
FS-3C report under `acceptance/filesystem-cleanup/2026-10-21/fs3c/`.
The [development guide](operating-and-development.md) records future placement
and disposable-output cleanup conventions.
