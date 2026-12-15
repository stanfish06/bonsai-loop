# 48h PGC clade and DE reference

Run from the repository root with the 48h-1 tree, membership CSV and cached
cell embedding listed in [48h-lineages.yaml](48h-lineages.yaml). The embedding
archive contains `cell_ids`, `labels` (leiden_sub) and `X_diffmap` from the
48h HVG data. These inputs and generated figures stay local.

```sh
uv run --no-sync python scripts/plot_lineages.py infra/runs/48h-lineages.yaml
```

Open `data/48h-1/lineages/lineages.pdf` for the DC3/DC4 overlays and six
root-relative gene trends. The same folder holds endpoint compositions in
`summary.csv`, path nodes and posterior changes in `trends.csv`, and projected
node coordinates in `projection.csv`.

## Using the helpers in a notebook

With a rooted tree, a pybonsai output object `out`, and a two-column DataFrame
`embedding` indexed by cell ID, draw on an existing axes as follows.

```python
from bonsai_loop import convergence as cv

lookup = cv.compute_tree_node_level_and_label(
    tree, "topological", cell_to_leaf=membership, cell_labels=labels
)
low = cv.find_converging_subtree(
    lookup, scores, 0.3, within_node_id="internal_node_1294", direction="below"
)
path, t = cv.backtrack_lineage(lookup, low.root_id)
xy = cv.project_tree_to_embedding(
    lookup, embedding, out.posterior_distance, node_ids=set(path) | low.node_ids
)
cv.overlay_tree_on_embedding(ax, lookup, xy, path)
cv.overlay_tree_on_embedding(ax, lookup, xy, low.node_ids, color="#D95319")
```

Omit `node_ids` in both projection and plotting to draw the whole tree.
Use `ancestor_id` in backtracking to start inside a clade. The default
search direction is `above`. Each search counts all nodes once and can
overlap another search.

For a mixed tree, `export_cellstates(..., keep_single_cell_ids=True)` or
`scripts/run_cellstates.py --keep-single-cell-ids` keeps individual IDs for
singleton groups. Use the resulting count table as one Sanity input and
read `cell_id_to_cs_id.csv` as the cell-to-leaf map. Individual cells map
to themselves. A separate group ID denotes a CellState even for a group
with one member. Inspect `lookup[node_id].cell_ids`, `.is_cellstate` and
`.identity`. Internal nodes have a flag of `None`. Missing labels contribute
to membership but are excluded from the denominator for identity.

## Run log, 2026-12-15

- Rerooted the existing 1,045-leaf CellState tree at the parent of cs_987.
  All 2,088 parent assignments agreed with the slide cache. Used cs_811
  (26 DE cells) for both deviation searches.
- Scoped both searches to internal_node_1294 (354 of 426 cells PGC-LC).
  The slide cutoff D > 1.3 selected internal_node_1370 with mean 1.319
  (21 PGC-LC and 33 DE). Exploratory D < 0.3 selected internal_node_1324
  with mean 0.279 (269 PGC-LC, 6 pPS-LC and 1 AE-LC).
- The 48-node and 42-node paths to these subtree roots share 41 nodes.
  The low path contains only one edge after the split. The high subtree
  is mixed, so these paths do not establish a PGC-specific contrast.
- Checked all 150 path entries against `slides/cache/refs_root.pkl` using
  the notebook's posterior expression units. The maximum absolute difference
  across 900 gene changes was below 0.000001.
- Verified mixed input separately on 60 simulated cells through Sanity,
  Bonsai, annotation and projection (10 pairs and 40 individual leaves).

```sh
BONSAI_BIN=build/bonsai-48h/bonsai uv run --no-sync python -m pytest -q tests/test_cellstates.py tests/test_convergence.py tests/test_bonsai_lib.py --tb=short
```

## Window means along a lineage

Page 3 of `lineages.pdf` overlays centered window means on raw node values.
`window_means.png` contains the same panels. In `window_means.csv`, each
row gives one lineage, center t, node count, gene, mean and population SD.
The SD measures variation among node estimates within the window.

```python
from bonsai_loop import gene_trend

path = gene_trend.lineage_expression(lookup, out, low.root_id, ["SOX17", "TFAP2C"])
settings = dict(window_size=0.15, step_size=0.01, min_n=2)
curves = gene_trend.window_mean(path, **settings)
# For one side of a module, average its genes at each node first.
module = path.mean(axis=1).to_frame("panel mean")
module_curve = gene_trend.window_mean(module, **settings)
```

Pass `ancestor_id` to start the path and its baseline inside a clade.
Use `relative_to_start=False` for absolute posterior log expression.
Omit the gene list for all fitted features with full IDs. For selections,
use full IDs or unique symbols. The YAML controls the run's window settings.

[The reference window rule](https://github.com/stanfish06/bioinfoLib/blob/58e14a3e9bd2803e25002d39d7a9db81fa0d81a4/src/bioinfoLib/scRNAseq/gene_trend.py#L7)
counts each node once in `[t - width/2, t + width/2)`. The grid can extend
less than one step past the last node. No percentile clipping is applied.
A centered window near a split can include downstream nodes specific to
each path. Read the actual split from the raw paths on page 2.

### 48h checks, 2026-12-15

- Raw trends, endpoint summary and projection CSVs matched the previous
  run byte for byte. All 860 genes at every path node matched the manual
  traversal and root subtraction from `notebooks/pgc-deviation.ipynb`.
- Width 0.15, step 0.01 and minimum 2 gave 145 high-D, 121 low-D and 163
  DE windows with 2–9 nodes each. All 2,574 six-gene rows matched the
  pinned `rolling_mean` exactly for center, mean and SD.
- For all 40 rows of `convergence_modules_cellstates_log1p_top15.csv`,
  all 15 genes per row were present. Averaging per-gene curves and
  smoothing the notebook's per-node module means agreed within 1.4e-15
  across 17,160 values.

```sh
OMP_NUM_THREADS=4 uv run --no-sync python -m pytest -q tests/test_gene_trend.py tests/test_convergence.py --tb=short
```
