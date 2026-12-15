"""Bonsai posterior expression along a lineage and centered means in branch length."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .bonsai_lib import get_bonsai_posteriors
from .convergence import TreeNodeExtraData, backtrack_lineage

if TYPE_CHECKING:
    from pybonsai import BonsaiOutput


def _select_features(feature_ids: list[str], genes: Iterable[str] | None):
    features = pd.Index(feature_ids)
    if not features.is_unique:
        raise ValueError("Bonsai feature IDs must be unique")
    if genes is None:
        return features, np.arange(len(features), dtype=np.intp)
    names = pd.Index([genes] if isinstance(genes, str) else list(genes))
    if names.empty or not names.is_unique:
        raise ValueError("provide a nonempty selection of distinct genes")
    positions = features.get_indexer(names)
    symbols = features.str.split(" ", n=1).str[0]
    for i in np.flatnonzero(positions < 0):
        matches = np.flatnonzero(symbols == names[i])
        if not len(matches):
            raise KeyError(f"gene {names[i]!r} missing from Bonsai features")
        if len(matches) > 1:
            raise ValueError(f"ambiguous symbol {names[i]!r}, use a full feature ID")
        positions[i] = matches[0]
    if len(np.unique(positions)) != len(positions):
        raise ValueError("two names select the same Bonsai feature")
    return names, positions


def lineage_expression(
    node_data_lookup: Mapping[str, TreeNodeExtraData],
    output: BonsaiOutput,
    node_id: str,
    genes: Iterable[str] | None = None,
    *,
    ancestor_id: str | None = None,
    relative_to_start: bool = True,
) -> pd.DataFrame:
    """
    Walk from the root or ancestor to node_id, including both ends.

    Rows are indexed by (node_id, cumulative t). Columns follow the supplied full
    feature IDs or unique symbols, or all fitted features in their original order.
    Subtract the first node's posterior log expression before smoothing unless
    relative_to_start is False.
    """
    ids, t = backtrack_lineage(node_data_lookup, node_id, ancestor_id=ancestor_id)
    names, positions = _select_features(output.feature_ids, genes)
    # The notebook uses log expression, while posterior_belief uses diffusion units.
    ltqs, _ = get_bonsai_posteriors(output.folder, ids)
    values = ltqs[positions].T
    if relative_to_start:
        values = values - values[0]
    index = pd.MultiIndex.from_arrays([ids, t], names=["node_id", "t"])
    return pd.DataFrame(values, index=index, columns=names)


def window_mean(
    path: pd.DataFrame,
    *,
    window_size: float,
    step_size: float,
    min_n: int = 1,
) -> pd.DataFrame:
    """
    Smooth one lineage_expression table in units of cumulative Bonsai t.

    Follow bioinfoLib.scRNAseq.gene_trend.rolling_mean. Centers start at
    min(t) and advance by step_size through the first grid point at or past
    max(t). Each node in [center - width/2, center + width/2) counts once.
    Skip windows with fewer than min_n nodes. Return one row per center and
    gene, with the node count, mean and population SD across nodes.
    """
    if not np.isfinite(window_size) or window_size <= 0:
        raise ValueError("window_size must be positive and finite")
    if not np.isfinite(step_size) or step_size <= 0:
        raise ValueError("step_size must be positive and finite")
    if not isinstance(min_n, (int, np.integer)) or min_n < 1:
        raise ValueError("min_n must be a positive integer")
    t = path.index.get_level_values("t").to_numpy(dtype=np.float64)
    if path.empty or not np.isfinite(t).all() or np.any(np.diff(t) < 0):
        raise ValueError("expected one nonempty lineage with finite, nondecreasing t")
    values = path.to_numpy(dtype=np.float64)
    centers = np.arange(t[0], t[-1] + step_size, step_size, dtype=np.float64)
    # Contiguous slices preserve tied nodes without a grid-by-node mask.
    left = np.searchsorted(t, centers - window_size / 2)
    right = np.searchsorted(t, centers + window_size / 2)
    keep = right - left >= min_n
    means = np.empty((int(keep.sum()), values.shape[1]), dtype=np.float64)
    sds = np.empty_like(means)
    for i, (lo, hi) in enumerate(zip(left[keep], right[keep])):
        window = values[lo:hi]
        means[i] = window.mean(axis=0)
        sds[i] = window.std(axis=0)
    return pd.DataFrame(
        {
            "t": np.repeat(centers[keep], values.shape[1]),
            "n": np.repeat((right - left)[keep], values.shape[1]),
            "gene": np.tile(path.columns.to_numpy(), len(means)),
            "mean": means.ravel(),
            "sd": sds.ravel(),
        }
    )
