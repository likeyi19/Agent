# EpiZooSeq regulatory sequence accessibility

Use `train_regulatory_sequence_model` to fit EpiZooSeq to group-level
accessibility, `predict_regulatory_sequences` to reuse a trained predictor, and
`evaluate_regulatory_predictions` to compare accepted predictions with
observations. EpiZooSeq predicts nonnegative continuous accessibility in the
cell-group context stored in the selected model. Existing DHS64 predictions
retain their DNase heads and evaluation measurements.

## Train with measured accessibility

Attach a peak-count H5AD and select its biological grouping field and groups.
Agent extracts EpiZoo cell embeddings with the applicable official model or a
selected accepted representation model. Training alone uses these vectors
in memory. Request a separate embedding step to retain the H5AD for reuse.
An uploaded or selected H5AD can supply `obsm['X_epizoo']`. For measured
cells, use unique cell IDs and matching group annotations. A recorded link
to the exact count source can supply the correspondence when annotations
are absent. The mean uses the native
`compute_cell_type_embeddings` with an explicit group order.

For ordinary peak counts, Agent sums raw counts over selected cells and divides
each group by its total counts across the original measured feature axis. It then
multiplies by one million. The count denominator is calculated before region
selection and splitting. The EpiZoo representation branch retains the
representation model's own cCRE vocabulary and preprocessing. The sequence
target branch retains the independent measured peak axis. For a prepared
group-by-peak H5AD, select the measurement and corresponding groups. Agent
uses those observed signal values directly. An explicit native CREsted
normalization request requires unnormalized, suitable signals and the installed
CREsted runtime.

Declare the reference assembly and use the exact coordinates in the source
matrix. Agent accepts a split annotation such as `var['split']` or explicit
validation and test chromosomes. A request can explicitly train on all supplied
regions. Each held-out designation remains in the downloadable training table.
The BICCN2 demonstration uses chromosomes 8 and 10 for validation and
chromosomes 9 and 18 for testing.

Standard training uses 20 epochs, a one-epoch frozen SEAM warm-up, head learning
rates of 0.0001, and a joint SEAM learning rate of 0.00001. Training initializes
the native model's SEAM from the installed official checkpoint. The native
trainer owns the loss, AMP, schedule and optimizer. Optional specialization
uses a selected annotation on training peaks or a separately supplied group
accessibility H5AD and an explicit epoch count. It starts another native trainer
from the trained weights with a fresh optimizer and zero warm-up epochs.

The downloadable model bundle contains the native state dictionary, fixed
ordered group embeddings, architecture, pinned tokenizer files and the model's
measurement. The training result records the original source, groups and
memberships, peak identities, losses and completed optimizer steps. Select an
accepted trained model or upload the bundle to predict or continue training.
Both reuse the stored group axis and vectors. Separate native weights need
the corresponding fixed embedding matrix, ordered groups and measurement.
Operators can package
compatible external checkpoint and embedding files using
`agent.tools.models.epizoo_sequence.write_bundle` and register the bundle
through `ScientificResourceLibrary.install_epizoo_sequence_model`.

## Predict and evaluate

Select EpiZooSeq and the trained model, then supply exact DNA, FASTA, BED or a
selected accepted DNA result. For genomic inputs, declare the queried assembly
and choose the compatible installed reference. The queried DNA may come from a
different species than the fixed cell context. The prediction metadata records
both. Choose all groups or an exact ordered subset. The native default is 512
**tokens**. Results include each sequence's original and used token counts.
Set `plot=True` to include the accessibility heatmap or genomic track plot.
The default delivers the numerical prediction without rendering a figure.

For a continuous genomic track, supply a zero-based half-open
`chrom:start-end` interval and the assembly. Agent binds its indexed genome
and invokes `epizoo.inference.track.predict_genomic_track`. The Figure 6e–f
method uses 2,114-base windows centered every 100 bases starting at the first
requested base. It pads contig-edge windows with N, averages separate
forward and reverse-complement predictions, then adds each mean to a
half-open slice around its center. The default radius is `window_size // 4`
(528 bases at the default width). At every requested genomic position the
native output divides the accumulated signal by the local window count.
Positions with zero covering windows have signal zero. Window width, center
step, coverage radius and data-loader settings can be supplied explicitly.

The genomic figure and genomic-position TSV/NPZ show that aggregated signal
and coverage. Separate downloads retain the averaged window result and both
orientations, including the exact nominal window coordinates, padded DNA,
raw predictions and token counts. Discrete DNA, FASTA and BED use ordinary
native sequence prediction.

To evaluate an accepted EpiZooSeq prediction, attach group-by-region H5AD with
matching assembly, coordinates, group identities and measurement semantics.
Alternatively attach TSV containing `condition`, `measurement`, `value`
and `provenance`, plus either `sequence_id` and `sequence_sha256`, or
`chrom`, `start`, `end` and `assembly`. Coordinates in the TSV are
zero-based and half-open. Use `peak_set` in TSV or choose the actual H5AD
peak-set field to report separate benchmark populations.

For a genomic-position comparison, attach a TSV with `chrom`, `position`,
`value`, `assembly`, `condition` and `measurement`, or a BigWig with its
reference assembly, measured signal and matching model group. The original
Figure 6e–f comparison uses Pearson on `log1p(x)` per matched group. Missing
BigWig bases are zero as in the notebook. The TSV compares only its explicitly
matched bases. The result records the observed and predicted measurements.
BigWig support uses the optional [sequence requirements](../../requirements/sequence.txt).
The [EpiZoo source manifest](../../third_party/epizoo/SOURCE.json) records the
official upstream revision for these native track interfaces and their original
Figure 6e–f notebook source.

Window and peak evaluation calculates global, per-group and per-peak PCC with
`log1p(1000 × max(x, 0))`. Undefined PCC values remain null and retain the
number of matched observations. The native density scatter uses
`log1p(max(x, 0))` and displays positive observed values. Read-only use and
downloads consume the accepted figures and statistics.

## Native Functions

The EpiZoo package exposes native model/configuration construction,
`compute_cell_type_embeddings`, `EpiZooSeqTrainer.train`,
`predict_seq_accessibility`, `predict_genomic_track`, `compare_genomic_track` and `pearson_corr_log`. For a direct track call, select an indexed library reference and a trained model, then enter the contig and half-open position range. Select native model and
sequence DataLoader construction, or reuse an accepted native object. Native
Functions calls the selected installed interface directly with zero model
provider calls.

## Signed sequence attribution and motif similarity

The [EpiZoo source manifest](../../third_party/epizoo/SOURCE.json) records the
published EpiZoo revision and the original Figure 6g–h attribution notebook.

`interpret_regulatory_sequences` uses a complete trained EpiZooSeq bundle
and the model’s fixed cell-group embeddings. Supply DNA, FASTA, BED, an exact
reference interval or the DNA output of an accepted result. A continuous
prediction can supply individual windows when their orientations are selected
explicitly. The DNA and model cell context may come from different species.
Choose actual DNA records and cell groups, or specify independent pairs.

Native Captum Integrated Gradients uses a zero DNABERT2 embedding baseline and
the scalar predicted accessibility for one cell group. The native defaults are
50 integration steps and Gaussian smoothing with sigma 1. Agent uses the
recorded model token limit and batches four interpolation steps at a time.
The optional zero-based half-open crop slices the output after attribution
over the full input. Tokenizer offsets retain the position of unknown spans and
of the informative tokens that follow them. Unknown tokens contribute no raw
nucleotide score. Native smoothing runs once over the full vector. The resulting
values at unknown or unencoded positions are excluded from logos, candidate
peaks and reported nucleotide extrema. Tables and NPZ masks distinguish encoded
coverage, informative bases, unknown tokens, and positions outside encoding.

For oriented track windows, the complete padded sequence and nominal window are
retained. Genomic coordinates cover only the intersection with the recorded
reference contig. Padded positions have sequence coordinates and an empty
genomic position. The crop, candidate windows and aligned segments each retain
their own sequence-relative span and physical genomic overlap. The figure legend
distinguishes unknown tokens, unencoded positions and contig padding.

`annotate_regulatory_motifs` can reuse accepted scores or consume independent
IUPAC strings, FASTA or MEME matrices. Attribution candidate defaults are five
positive windows with a native window setting of 15. Positive and negative
modes run separately when both are requested. The native extractor preserves
candidate order, boundaries and masked queries. Candidate peaks use informative
bases, and ineligible bases inside a native candidate window are masked as N.
MEME Suite `iupac2meme` converts
each consensus independently with uniform DNA background, zero conversion
pseudocount and an assumed site count of 20. This site count is a conversion
convention. Tomtom retains its local statistical defaults, including Euclidean
distance, q-value cutoff 0.5 and the query background. Select an installed
collection or supply a native MEME reference. Downloads include complete native
match rows and alignments, plus a coordinate table that records the candidate
window and aligned segment separately. The combined overview displays the first
native reported match for each candidate. In Results, choose a DNA record, cell
group and candidate to inspect all matches in native report order with their
P-values, E-values, Q-values, offsets, overlaps and stored native alignments.
Candidates with zero reported matches remain visible.

The aligned attribution view shares axes and a contribution scale across cell
groups for the same DNA. Select one group for its individual profile. The
publication provides downloadable PNGs, and **Rebuild view** draws from accepted
attribution arrays and native match artifacts. Selecting existing views, reading
results, and rebuilding do not invoke attribution or Tomtom.

Attribution describes model-predicted accessibility contributions. Tomtom
describes motif similarity. Experimental binding and causal regulation require
separate evidence. Direct Native Functions calls expose the original EpiZoo
attribution, candidate extraction and logo interfaces, and MEME Suite conversion
and comparison, through the existing structured execution path.
