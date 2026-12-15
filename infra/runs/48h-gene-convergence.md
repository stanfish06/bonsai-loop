# Gene contributions to D and ΔD

The 48h check uses the fitted CellState tree, root and DE reference from
[48h-lineages.yaml](48h-lineages.yaml). It needs the rebuilt pybonsai extension.
From the repository root with the cached NLopt checkout, run

```sh
nix develop -c env CMAKE_BUILD_PARALLEL_LEVEL=4 CMAKE_ARGS=-DFETCHCONTENT_FULLY_DISCONNECTED=ON uv pip install --no-deps --reinstall -e packages/pybonsai
OMP_NUM_THREADS=4 uv run --no-sync python -m pytest -q packages/pybonsai/tests/test_core.py tests/test_convergence.py --tb=short
uv run --no-sync python scripts/check_gene_convergence.py infra/runs/48h-gene-convergence.yaml
```

## Pairwise Dg

Only the strict upper triangle is stored, in SciPy condensed order. With n
nodes, each gene or module has n × (n − 1) / 2 entries. The default uses
leaves in Bonsai output order. Pass `node_ids` to choose nodes and their order.
The query selects feature columns before computing posterior covariance and
path sums. Named modules share one calculation over the union of their genes.

```python
from bonsai_loop import convergence as cv
from scipy.spatial.distance import squareform

panel = [g for g in out.feature_ids if g.split()[0] in {"SOX17", "FOXA2", "PRDM1"}]
pairwise = cv.compute_pairwise_gene_convergence
genes = pairwise(out, genes=panel)
mean = pairwise(out, genes=panel, aggregate="mean")
weighted = pairwise(out, genes=panel, weights=[1, 2, 3])
sets = pairwise(out, gene_sets={"panel": panel, "example": dict(zip(panel, [1, 2, 3]))})
# Expand only the first module for a heatmap, using sets.node_ids as axis labels.
image = squareform(sets.values[:, 0])
```

The columns follow the requested order and are listed in `result.columns`.
Use exact fitted feature IDs. For a soft weighted mean, omit `genes` and
pass weights covering every feature. For additive scores, use
`aggregate="contribution"` to divide by the full fitted gene count.
Use `cv.iter_gene_convergence_pairs(out, genes=panel, batch_size=1024)`
to stream small DataFrames when the complete result is too large. It takes
the same aggregation options. The compact result omits reversed pairs and
the diagonal in both APIs.

## One reference and directed branches

Pairwise Dg uses the fitted output alone. Its first query caches root path sums.
Only ΔDg uses the user-rooted node lookup to orient branches. The two tables
below have a row per node and a column per fitted feature.
For branches the row ID is the child. The default ΔDg is unscaled and masks
the root, the path to the reference and branches below the reference.
Set `normalize_by_branch_length=True` for ΔDg per unit of Bonsai t.

```python
import numpy as np
import pandas as pd
from bonsai_loop import convergence as cv

dg = cv.compute_gene_convergence(out, reference_node_id="cs_811", node_ids=lookup)
delta_dg = cv.compute_gene_delta_convergence(lookup, out, reference_node_id="cs_811")

# Use a subset of full Bonsai feature IDs and any feature weights aligned to the columns.
scores = dg  # or delta_dg
panel = [g for g in scores.columns if g.split()[0] in {"SOX17", "FOXA2", "PRDM1"}]
aggregate = cv.aggregate_gene_scores
all_genes = aggregate(scores)
hard = aggregate(scores, genes=panel)
# Replace these test weights with module weights indexed by fitted feature ID.
weights_by_gene = pd.Series(np.linspace(0.1, 0.9, scores.shape[1]), index=scores.columns)
soft_weighted = aggregate(scores, weights=weights_by_gene)
hard_weighted = aggregate(scores, genes=panel, weights=weights_by_gene)
```

The default mean is sum(w_g × score_g) / sum(w_g) over the chosen genes.
Omitting weights sets each weight to one. For an ordered subset, a positional
weight vector follows the supplied gene order. Use indexed weights with sets.
Feature IDs include the Ensembl ID when it was present in the Bonsai input.

For the share of the full score, pass the complete table and use
`mode="contribution"`. The denominator is the full feature count G.

```python
part = aggregate(scores, genes=panel, mode="contribution")
rest = aggregate(scores, genes=scores.columns.difference(panel), mode="contribution")
# part + rest equals all_genes at every defined node.
```

For weighted contributions to sum to the original score, weights across
modules must sum to one for each gene. Arbitrary module weights are valid
for a weighted mean. No automatic splitting across overlapping modules occurs.

## 48h run, 2026-12-15

Each gene's direct distance includes the posterior variance of the difference,
including covariance, in the diffusion basis. Dg subtracts this distance from
the sum of the same gene's distances along the tree path. Averaging across
860 genes recovered the scalar D on 2,088 nodes and ΔD on 2,028 unmasked
branches to within 8e-15. The script also checks complementary additive
contributions and both weighted means. The test weights in the YAML serve
only to check arithmetic.

All 545,490 unique leaf pairs matched independently computed scalar D to
within 1.5e-14. The six selected columns matched the all-feature calculation.
The split APIs reproduced the previous single-reference Dg to within 3.6e-15
and ΔDg exactly, including the mask.

Outputs under `data/48h-1/gene_convergence/` include

- `scores.npz` with Dg, delta_Dg, node_ids, feature_ids and reference
- `pair_panel.npz` with 545,490 × 6 Dg values, panel_mean, node_ids and feature_ids
- `panel_scores.csv` with means and additive contributions for the six genes in the lineage YAML
- `gene_contrasts.csv` with changes in Dg from the shared ancestor to each selected subtree root, the high-minus-low contrast, and that contrast divided by G
- `run.log` with the numerical checks

The high and low paths after internal_node_1323 contain seven branches and
one branch respectively. The high subtree contains 21 PGC-LC and 33 DE cells.
The contrast describes those endpoints and does not establish PGC specificity.
