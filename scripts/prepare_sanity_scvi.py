"""Align Sanity 2 posterior LTQs to the original cell depths. Never export the count matrix."""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


def sanity_batches(run: Path, batch, cell_ids, gene_ids):
    """Yield Sanity rows in posterior gene order and the matching cell positions."""
    cell_ids, gene_ids = pd.Index(cell_ids), pd.Index(gene_ids)
    if not cell_ids.is_unique or not gene_ids.is_unique:
        raise ValueError("Duplicate cell or gene IDs")
    for name in np.unique(batch):
        folder = run / "merge_sanity" / "sanity" / name
        cells = pd.Index((folder / "cellID.txt").read_text().splitlines())
        genes = pd.Index((folder / "geneID.txt").read_text().splitlines())
        ci = cell_ids.get_indexer(cells)
        gi = genes.get_indexer(gene_ids)
        if (
            not cells.is_unique
            or set(cells) != set(cell_ids[batch == name])
            or np.any(gi < 0)
        ):
            raise ValueError(f"{name}: Sanity cell or gene mismatch")
        mu = np.loadtxt(folder / "mu.txt", dtype=np.float64, ndmin=1)
        delta = np.loadtxt(folder / "delta.txt", dtype=np.float64, ndmin=2)
        if delta.shape != (len(genes), len(cells)) or mu.shape != (len(genes),):
            raise ValueError(f"{name}: invalid Sanity dimensions")
        yield folder, ci, gi, mu[gi], (mu[:, None] + delta)[gi].T


def prepare(run: Path, output: Path) -> None:
    a = ad.read_h5ad(run / "prepare/input.h5ad")
    depth = np.asarray(a.X.sum(axis=1), dtype=np.float64).reshape(-1)
    if not np.all(depth > 0):
        raise ValueError("Empty cells")
    batch = a.obs["batch"].astype(str).to_numpy(dtype=str)
    ltq = np.full(a.shape, np.nan, dtype=np.float32)
    for folder, ci, gi, _, x in sanity_batches(run, batch, a.obs_names, a.var_names):
        ltq[ci] = x
        print(folder.name, len(ci), "cells", len(gi), "genes")
    if not np.isfinite(ltq).all() or not np.isfinite(depth).all():
        raise ValueError("Nonfinite posterior or library size")
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("xb") as f:
        np.savez(
            f,
            ltq=ltq,
            depth=depth,
            batch=batch,
            cells=a.obs_names.to_numpy(dtype=str),
            genes=a.var_names.to_numpy(dtype=str),
            source="per-batch Sanity mu + delta",
        )
    print(
        "sum(exp(LTQ)) min, median, max", np.quantile(np.exp(ltq).sum(1), [0, 0.5, 1])
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.run, args.output)
