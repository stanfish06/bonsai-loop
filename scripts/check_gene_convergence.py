"""Validate per-gene scores against scalar convergence on a configured lineage tree."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pybonsai import BonsaiOutput
from ruamel.yaml import YAML

from bonsai_loop import bonsai_lib as bl, convergence as cv


def check_table(table, expected, panel, weight_range):
    aggregate = cv.aggregate_gene_scores
    full = aggregate(table)
    np.testing.assert_allclose(full, expected, atol=1e-10, rtol=1e-10)
    rest = table.columns.difference(panel)
    parts = aggregate(table, panel, mode="contribution") + aggregate(
        table, rest, mode="contribution"
    )
    np.testing.assert_allclose(parts, expected, atol=1e-10, rtol=1e-10)
    # Test nonuniform hard and soft means independently of the matrix product.
    weights = pd.Series(np.linspace(*weight_range, table.shape[1]), index=table.columns)
    for selected in (None, panel):
        genes = table.columns if selected is None else selected
        subset = table.loc[:, genes].to_numpy()
        np.testing.assert_allclose(
            aggregate(table, selected), subset.mean(axis=1), atol=1e-10
        )
        weighted = np.average(subset, axis=1, weights=weights.loc[genes])
        np.testing.assert_allclose(
            aggregate(table, selected, weights), weighted, atol=1e-10
        )
    pieces = aggregate(table, weights=weights, mode="contribution") + aggregate(
        table, weights=1 - weights, mode="contribution"
    )
    np.testing.assert_allclose(pieces, expected, atol=1e-10, rtol=1e-10)
    print(
        f"{full.notna().sum()} defined rows, maximum absolute reconstruction error {np.nanmax(np.abs(full - expected)):.3g}"
    )
    return pd.DataFrame(
        {
            "all": full,
            "panel_mean": aggregate(table, panel),
            "panel_contribution": aggregate(table, panel, mode="contribution"),
            "other_contribution": aggregate(table, rest, mode="contribution"),
        }
    )


def check_pairs(out, folder, settings, panel, weight_range, dest):
    """Compare streamed Dg means with independent scalar tree and direct distances."""
    direct = out.posterior_distances(leaves_only=True, threads=settings["threads"])
    ids = direct.node_ids
    expected = (
        bl.get_pdists_on_tree_euclidean(folder / "tree.nwk", folder, ids)
        - direct.values
    )
    order = pd.Index(ids)
    batch_size = settings["batch_size"]
    print(
        f"Checking {len(expected)} pairs across {len(panel)} selected and {out.n_features} total genes",
        flush=True,
    )
    selected = cv.compute_pairwise_gene_convergence(
        out, ids, genes=panel, batch_size=batch_size
    )
    weights = np.linspace(*weight_range, len(panel))
    modules = cv.compute_pairwise_gene_convergence(
        out,
        ids,
        gene_sets={"panel": panel, "test_weights": dict(zip(panel, weights))},
        batch_size=batch_size,
    )
    np.testing.assert_allclose(
        modules.values[:, 0], selected.values.mean(axis=1), atol=1e-11
    )
    np.testing.assert_allclose(
        modules.values[:, 1],
        np.average(selected.values, axis=1, weights=weights),
        atol=1e-11,
    )
    offset = 0
    max_error = 0.0
    for batch in cv.iter_gene_convergence_pairs(out, batch_size=batch_size):
        i, j = (order.get_indexer(batch.index.get_level_values(k)) for k in (0, 1))
        slots = i * (2 * len(ids) - i - 1) // 2 + j - i - 1
        np.testing.assert_array_equal(slots, np.arange(offset, offset + len(batch)))
        scores = batch.to_numpy().mean(axis=1)
        target = expected[offset : offset + len(batch)]
        np.testing.assert_allclose(
            batch[panel].to_numpy(),
            selected.values[offset : offset + len(batch)],
            atol=1e-11,
            rtol=0,
        )
        np.testing.assert_allclose(scores, target, atol=1e-10, rtol=1e-10)
        max_error = max(max_error, np.max(np.abs(scores - target)))
        offset += len(batch)
    if offset != len(expected):
        raise ValueError(f"checked {offset} pairs, expected {len(expected)}")
    print(f"{offset} leaf pairs, maximum absolute reconstruction error {max_error:.3g}")
    dest.mkdir(parents=True, exist_ok=True)
    np.savez(
        dest / "pair_panel.npz",
        node_ids=np.array(ids),
        feature_ids=np.array(panel),
        Dg=selected.values,
        panel_mean=modules.values[:, 0],
    )


def main(config):
    yaml = YAML(typ="safe")
    cfg = yaml.load(config)
    run = yaml.load(Path(cfg["lineages"]))
    dest = Path(cfg["output"])
    folder = Path(run["tree"])
    out = BonsaiOutput(folder)
    idx = {n: i for i, n in enumerate(out.node_ids)}
    tree = bl.Layout_Tree()
    tree.from_newick(bl.read_newick(folder / "tree.nwk"), node_id_to_vert_ind=idx)
    tree.root.storeParent()
    root = tree.get_vert_ind_to_node_DF()[idx[run["root_leaf"]]].parentNode
    tree.reset_root(root.vert_ind)
    lookup = cv.compute_tree_node_level_and_label(tree, "topological")
    ref = run["reference"]
    normalize = cfg["normalize_by_branch_length"]
    mask = cfg["mask_irrelevant_reference_nodes"]
    dg = cv.compute_gene_convergence(out, ref, node_ids=lookup)
    delta = cv.compute_gene_delta_convergence(
        lookup,
        out,
        ref,
        normalize_by_branch_length=normalize,
        mask_irrelevant_reference_nodes=mask,
    )
    scores = cv.compute_mean_deviation_to_references(lookup, [ref], folder)
    cv.compute_delta_deviation_from_parent(
        lookup,
        [ref],
        normalize_by_branch_length=normalize,
        bonsai_output_folder=folder,
        mask_irelevent_reference_nodes=mask,
    )
    expected_delta = np.array(
        [
            np.nan
            if nd.delta_deviation_from_parent is None
            else nd.delta_deviation_from_parent[ref]
            for nd in lookup.values()
        ],
        dtype=np.float64,
    )
    symbols = [gene.split(" ")[0] for gene in dg.columns]
    if any(symbols.count(g) != 1 for g in run["genes"]):
        raise ValueError("each panel gene must match one feature")
    panel = [dg.columns[symbols.index(g)] for g in run["genes"]]
    if cfg.get("all_leaf_pairs"):
        check_pairs(
            out, folder, cfg["all_leaf_pairs"], panel, cfg["test_weight_range"], dest
        )
    print(f"Dg towards {ref} over {out.n_features} genes")
    d_check = check_table(
        dg,
        np.array([scores[n] for n in dg.index], dtype=np.float64),
        panel,
        cfg["test_weight_range"],
    )
    print("ΔDg towards the same reference")
    delta_check = check_table(delta, expected_delta, panel, cfg["test_weight_range"])
    paths = {}
    for side in ("above", "below"):
        subtree = cv.find_converging_subtree(
            lookup,
            scores,
            run[side],
            within_node_id=run["within_node_id"],
            direction=side,
        )
        paths[side], _ = cv.backtrack_lineage(lookup, subtree.root_id)
    shared = set(paths["above"]).intersection(paths["below"])
    split = next(n for n in reversed(paths["above"]) if n in shared)
    contrasts = pd.DataFrame(index=dg.columns)
    for side, path in paths.items():
        branch_ids = path[path.index(split) + 1 :]
        change = dg.loc[path[-1]] - dg.loc[split]
        if not normalize and not delta.loc[branch_ids].isna().any().any():
            np.testing.assert_allclose(
                delta.loc[branch_ids].sum(axis=0), change, atol=1e-10
            )
        contrasts[side] = change
        print(
            f"{split} to {path[-1]} ({side}), {len(branch_ids)} branches, change in D {change.mean():.6g}"
        )
    contrasts["difference"] = contrasts["above"] - contrasts["below"]
    contrasts["contribution_to_difference"] = contrasts["difference"] / out.n_features
    dest.mkdir(parents=True, exist_ok=True)
    contrasts.to_csv(dest / "gene_contrasts.csv")
    pd.concat({"D": d_check, "delta_D": delta_check}, axis=1).to_csv(
        dest / "panel_scores.csv"
    )
    np.savez(
        dest / "scores.npz",
        node_ids=dg.index.to_numpy(dtype=str),
        feature_ids=dg.columns.to_numpy(dtype=str),
        reference=ref,
        Dg=dg.to_numpy(),
        delta_Dg=delta.to_numpy(),
    )
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    main(parser.parse_args().config)
