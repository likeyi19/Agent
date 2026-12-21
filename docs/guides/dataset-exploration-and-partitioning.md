# AnnData metadata exploration and cell partitioning

## Inspect stored data

`inspect_scATAC` reports the cell and feature axes, index examples, matrix
storage and dtype, and available sparse storage statistics. It reads the H5AD
layout and selected metadata without decoding matrix values. Dense matrix
density is unavailable. The inspection also works when an embedding H5AD
has no X.

Inspection lists `obs`, `var`, `obsm`, `varm`, `obsp`, `varp`, `layers`,
`uns` and `raw` structures and reports available shapes. Metadata previews
include types, missing and distinct counts, low-cardinality category counts,
and finite numerical descriptions. Bounded comparisons of low-cardinality
cell fields record literal label agreement and observed correspondences. Use
a selected field or explicit statistics to explore beyond the preview. An
observed feature index or metadata label is a fact about the file. Biological
identity, assembly and processing provenance require their own evidence.

## Calculate metadata statistics

`summarize_cell_observations` works on `axis=obs` (default) or `axis=var`.
Use `fields` for one or several exact metadata columns and `groupby` for an
exact grouping column on the same axis.

- `analysis=summary` tabulates total, missing and distinct counts.
- `analysis=counts` enumerates observed categories, with counts and proportions
  of all rows and of labeled rows, either overall or per group. For example,
  `fields=shade` and `groupby=location` count each shade at each location.
  Listing both in `fields` alone gives two separate marginal distributions.
- `analysis=numerical` describes finite values. The default includes valid
  count, mean, sample standard deviation, minimum, quartiles and maximum.
  `metrics` selects the desired statistics. The earlier `groupby`,
  `value_field` and `statistic` interface retains its accepted grouped result.
- `analysis=comparison` pairs each selected field with `groupby` on the same
  axis. It reports sparse cross-tabulation, paired and marginal denominators,
  and literal label agreement among complete pairs.

The full requested table is available as `statistics.tsv`. The result preview
is bounded, and exact categorical counts and associations can be read again
from accepted results. Request `figure=plot` for counts, group composition,
numerical distributions or a cross-tabulation heatmap. Request
`figure=proportion` for category proportions with all observations within
each selected group as the denominator.

## Concatenate cells

Ask AI Research to combine specific H5AD files or accepted datasets, in order.
For example, “Combine samples A, B and C by cells. Keep shared features,
label the source column study, use keys A, B and C, and append the key to
each cell ID with a hyphen.” The resulting H5AD can be downloaded or used
as the input to a later operation. The metadata records the ordered source
digests, sizes of the cell and feature axes, options and AnnData version.

`concat_cells` calls `anndata.concat` along observations. An inner join keeps
shared features and an outer join takes their union. When feature sets differ
or a future input cannot yet be inspected, AI Research asks for the join if
unspecified. Native outer alignment normally fills missing sparse entries
with zero and dense entries with missing values. A missing measurement need
not mean a biological zero. Check that feature names have comparable meaning
across inputs.

Native options include `join`, `merge`, `uns_merge`, `label`, `keys`,
`index_unique`, `fill_value` and `pairwise`. By default AnnData keeps cell
IDs, including duplicates, adds no source column and omits non-axis metadata
controlled by the merge strategies. Choose `index_unique` for overlapping
barcodes when a later operation needs unique IDs. A supplied `label` writes
to that column, so choose a fresh name to preserve an existing annotation.

For joint reference integration, identify the reference files and any
separate query. If each reference file represents a batch, a source column
can identify the batches. Otherwise specify the existing batch field. An
already merged reference can go directly to integration. Concatenation
performs no normalization, embedding or batch correction.

## Filter cells

For `subset_cells`, `criteria={"field_1":"sample","notna_1":true}` retains
cells with a non-missing sample. Use `isna_1` to retain missing observations.
These predicates use pandas missingness on the stored column. Strings such
as `NA`, `Unknown` and `control` remain ordinary labels. No category choice
is needed. Add conditions such as `"field_2":"depth","ge_2":5` to intersect
with a numeric range. Category exclusion alone still retains missing values.

## Partition cells

`split_cells` partitions the complete dataset. Use `subset_cells` to filter
by observation predicates. The partition methods are:

- `random` allocates individual cells.
- `stratified` allocates individual cells using the exact observation
  `field` as the stratum.
- `groupwise` keeps whole observed groups of the exact `field` together.
  With just the field it publishes one H5AD per observed value, in order
  of first appearance. Cells keep their source order and unused category
  levels produce no files. The composition records each typed value and
  cell count. No allocation sizes or seed are needed. An explicit
  `n_subsets` must agree with the actual output count. AI Research can
  bind a count written in words by quoting the count and its surrounding
  clause. A mismatch reports both counts and stops before publication.
  To randomize whole groups, supply sizes in units of groups.

For randomized allocations specify relative `proportions` such as `2:1`, `2/3,1/3` or `67%,33%`,
or absolute `counts` such as `30,20,remainder`. All subsets receive positive
sizes, and the sizes cover the full population of allocation units. Relative
sizes are apportioned by largest remainder with ties resolved in subset order.
For multiway splits, each sklearn call allocates the next integer size from
the remaining population. Native applicability applies at each step.

`names` optionally supplies ordered subset names. In AI Research, request
each name in allocation order.
Use one distinct printable name per subset. Omit the argument to use
`Subset 1`, `Subset 2`, and so on. Random methods default to seed 42.
For explicit group assignment, specify the observed values for each subset.
Each observed group must be assigned once.
Explicit assignments use the group-wise method and need no size or seed.
For a complement, use the indexed form of `groups`, for example
`{"group_1_1":"red","group_1_2":"blue","remainder_2":"all other shades"}`.
Each `group_I_J` supplies label J for subset I. A single `remainder_I`
reserves its own position for all observed groups left after the explicit
assignments. Its string records the request wording. The key determines
the operation, so a real label such as `"other"` remains an ordinary label
when supplied as `group_I_J`. Every subset must be nonempty. The same
one-based positions determine the order of explicit or default names.
Missing values in a selected grouping or stratification field require an
applicable source or field that associates every cell with a group.

Each subset H5AD retains source observation order within its membership and
the complete ordered feature axis. AnnData slices the aligned metadata,
layers, representations and pairwise graphs. Recompute graphs or coordinates
for local downstream analyses when the method requires them. The publication
also contains the complete cell assignment table and provenance. The
source row position identifies each cell even when barcodes repeat. A
stratification or grouping field supplies the composition figure.
When an analysis consumes a partition member, its direct lineage points to
that member. The originating partition retains the complete collection.

In AI Research, select a named result or refer to its position in the accepted
partition. When several datasets are compatible with a new request, the
existing selection interaction offers their exact identities.
