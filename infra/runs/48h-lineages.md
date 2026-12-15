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
