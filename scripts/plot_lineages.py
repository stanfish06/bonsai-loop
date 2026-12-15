"""Compare posterior expression along two clade paths and a DE reference path."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from pybonsai import BonsaiOutput
from ruamel.yaml import YAML

from bonsai_loop import bonsai_lib as bl, convergence as cv, gene_trend

COLORS = {"above": "#0072BD", "below": "#D95319", "DE": "#77AC30", "shared": "#41464B"}
LABELS = {
    "above": "High D",
    "below": "Low D",
    "DE": "DE reference",
    "shared": "Shared path",
}


def plot_window_means(raw, windows, genes, settings):
    names = raw.lineage.unique()
    fig = Figure(figsize=(10, 1.65 * len(genes) + 1), layout="constrained")
    axes = fig.subplots(
        len(genes), len(names), sharex=True, sharey="row", squeeze=False
    )
    for col, name in enumerate(names):
        path = raw[raw.lineage == name]
        smooth = windows[windows.lineage == name]
        axes[0, col].set_title(LABELS[name], color=COLORS[name])
        for row, gene in enumerate(genes):
            ax = axes[row, col]
            if col == 0:
                ax.set_ylabel(gene)
            ax.axhline(0, lw=0.6, color="0.82", zorder=0)
            ax.plot(path.t, path[gene], ".-", color="0.55", ms=4, lw=0.7)
            curve = smooth[smooth.gene == gene]
            # A missing window breaks the curve at sparsely sampled branches.
            breaks = curve.t.diff() > 1.5 * settings["step_size"]
            for _, segment in curve.groupby(breaks.cumsum()):
                ax.plot(
                    segment.t,
                    segment["mean"],
                    color=COLORS[name],
                    lw=1.8,
                    marker="." if len(segment) == 1 else None,
                )
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        f"Posterior log expression change from root\n"
        f"Gray points show nodes. Colored lines show means over {settings['window_size']:g} "
        f"units of t (at least {settings.get('min_n', 1)} nodes).",
        fontsize=12,
    )
    fig.supxlabel("Cumulative Bonsai t from root")
    return fig


def main(config):
    cfg = YAML(typ="safe").load(config)
    dest = Path(cfg["output"])
    folder = Path(cfg["tree"])
    out = BonsaiOutput(folder)
    with np.load(cfg["embedding"], allow_pickle=False) as z:
        columns = cfg["components"]
        embedding = pd.DataFrame(
            z["X_diffmap"][:, np.array(columns) - 1],
            index=z["cell_ids"],
            columns=[f"DC{c}" for c in columns],
        )
        labels = pd.Series(z["labels"], index=embedding.index)
    membership = pd.read_csv(cfg["membership"], header=None, index_col=0, dtype=str)[1]
    idx = {n: i for i, n in enumerate(out.node_ids)}
    tree = bl.Layout_Tree()
    tree.from_newick(bl.read_newick(folder / "tree.nwk"), node_id_to_vert_ind=idx)
    tree.root.storeParent()
    root = tree.get_vert_ind_to_node_DF()[idx[cfg["root_leaf"]]].parentNode
    tree.reset_root(root.vert_ind)
    lookup = cv.compute_tree_node_level_and_label(
        tree, "topological", cell_to_leaf=membership, cell_labels=labels
    )
    ref = cfg["reference"]
    scores = cv.compute_mean_deviation_to_references(lookup, [ref], folder)
    subtrees = {
        side: cv.find_converging_subtree(
            lookup,
            scores,
            cfg[side],
            within_node_id=cfg["within_node_id"],
            direction=side,
        )
        for side in ("above", "below")
    }
    endpoints = {side: s.root_id for side, s in subtrees.items()} | {"DE": ref}
    paths = {}
    stats = []
    trends = []
    windows = []
    genes = cfg["genes"]
    for name, endpoint in endpoints.items():
        path = gene_trend.lineage_expression(lookup, out, endpoint, genes)
        ids = path.index.get_level_values("node_id").tolist()
        paths[name] = ids
        trends.append(
            path.reset_index().assign(lineage=name, D=[scores[n] for n in ids])
        )
        if "window_mean" in cfg:
            smooth = gene_trend.window_mean(path, **cfg["window_mean"])
            windows.append(smooth.assign(lineage=name))
        cells = lookup[endpoint].cell_ids
        subtree = subtrees.get(name)
        stats.append(
            dict(
                lineage=name,
                endpoint=endpoint,
                path_nodes=len(ids),
                t=path.index.get_level_values("t")[-1],
                subtree_nodes=len(subtree.node_ids) if subtree else 1,
                mean_D=subtree.average_score if subtree else scores[endpoint],
                cells=len(cells),
                **labels.loc[list(cells)].value_counts().to_dict(),
            )
        )
    summary = pd.DataFrame(stats).fillna(0)
    trends = pd.concat(trends, ignore_index=True)
    print(summary.to_string(index=False), flush=True)
    nodes = set().union(*paths.values(), *(s.node_ids for s in subtrees.values()))
    print(f"Projecting {len(nodes)} nodes onto {columns}", flush=True)
    xy = cv.project_tree_to_embedding(
        lookup, embedding, out.posterior_distance, node_ids=sorted(nodes), k=cfg["k"]
    )
    dest.mkdir(parents=True, exist_ok=True)
    summary.to_csv(dest / "summary.csv", index=False)
    trends[["lineage", "node_id", "t", "D", *genes]].to_csv(
        dest / "trends.csv", index=False
    )
    xy.to_csv(dest / "projection.csv", index_label="node_id")
    with PdfPages(dest / "lineages.pdf") as pdf:
        fig = Figure(figsize=(9, 6.6))
        fig.subplots_adjust(bottom=0.20, top=0.93, wspace=0.25)
        axes = fig.subplots(1, 2, sharex=True, sharey=True)
        for ax in axes:
            ax.scatter(*embedding.to_numpy().T, s=5, c="#D5D8DC", lw=0, rasterized=True)
            ax.set(xlabel=embedding.columns[0], xticks=[], yticks=[])
            ax.set_aspect("equal", adjustable="box")
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel(embedding.columns[1])
        axes[0].set_title("Root to each endpoint")
        axes[1].set_title("Selected subtrees and member cells")
        shared = {n for n in nodes if sum(n in p for p in paths.values()) > 1}
        for name, ids in paths.items():
            cv.overlay_tree_on_embedding(
                axes[0],
                lookup,
                xy,
                ids,
                color=COLORS[name],
                linewidth=1.8,
                node_size=6,
                label=LABELS[name],
            )
            cells = lookup[ids[-1]].cell_ids
            axes[1].scatter(
                *embedding.loc[list(cells)].to_numpy().T,
                s=14,
                color=COLORS[name],
                alpha=0.6,
                lw=0,
                label=f"{LABELS[name]} ({len(cells)} cells)",
            )
            if name in subtrees:
                cv.overlay_tree_on_embedding(
                    axes[1],
                    lookup,
                    xy,
                    subtrees[name].node_ids,
                    color=COLORS[name],
                    node_size=10,
                )
        cv.overlay_tree_on_embedding(
            axes[0],
            lookup,
            xy,
            shared,
            color=COLORS["shared"],
            linewidth=1.8,
            label=LABELS["shared"],
        )
        for ax in axes:
            for name, n in endpoints.items():
                ax.scatter(
                    *xy.loc[n],
                    s=95,
                    color=COLORS[name],
                    edgecolor="black",
                    marker="*" if name == "DE" else "o",
                    zorder=5,
                )
            ax.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.07),
                frameon=False,
                ncol=2,
                fontsize=9,
            )
        axes[0].scatter(
            *xy.loc[root.nodeId], s=55, facecolor="white", edgecolor="black", zorder=6
        )
        pdf.savefig(fig, dpi=200, bbox_inches="tight")
        fig.savefig(dest / "overlay.png", dpi=150, bbox_inches="tight")
        rows = (len(genes) + 1) // 2
        fig = Figure(figsize=(9, 2.45 * rows + 0.6), layout="constrained")
        axes = fig.subplots(rows, 2, squeeze=False, sharex=True).ravel()
        common = trends[trends.node_id.isin(shared)]
        for ax, gene in zip(axes, genes):
            for name, frame in trends.groupby("lineage", sort=False):
                ax.plot(frame["t"], frame[gene], color=COLORS[name], label=LABELS[name])
                ax.scatter(
                    frame["t"].iloc[-1],
                    frame[gene].iloc[-1],
                    color=COLORS[name],
                    s=20,
                    zorder=4,
                )
            for i, (_, frame) in enumerate(common.groupby("lineage")):
                ax.plot(
                    frame["t"],
                    frame[gene],
                    color=COLORS["shared"],
                    lw=1.5,
                    label=LABELS["shared"] if i == 0 else None,
                )
            ax.axhline(0, color="0.75", lw=0.7, zorder=0)
            ax.set_title(gene)
            ax.spines[["top", "right"]].set_visible(False)
        if len(genes) % 2:
            axes[-1].set_visible(False)
        fig.supxlabel("Cumulative Bonsai t from root")
        fig.supylabel("Posterior log expression change from root")
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            loc="outside upper center",
            ncol=4,
            frameon=False,
        )
        pdf.savefig(fig)
        fig.savefig(dest / "trends.png", dpi=150)
        if windows:
            smoothed = pd.concat(windows, ignore_index=True)
            smoothed[["lineage", "t", "n", "gene", "mean", "sd"]].to_csv(
                dest / "window_means.csv", index=False
            )
            fig = plot_window_means(trends, smoothed, genes, cfg["window_mean"])
            pdf.savefig(fig)
            fig.savefig(dest / "window_means.png", dpi=150)
    print(dest / "lineages.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    main(parser.parse_args().config)
