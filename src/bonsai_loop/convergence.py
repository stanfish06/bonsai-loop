from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from itertools import batched, combinations
from operator import gt, lt
from pathlib import Path
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import squareform
from tqdm import tqdm

from .bonsai_lib import _load_bonsai_output, get_pdists_posterior
from .bonsai_lib.bonsai.bonsai_treeHelpers import Tree, TreeNode  # type: ignore[import]

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.collections import LineCollection
    from pybonsai import BonsaiOutput


@dataclass
class TreeNodeExtraData:
    """
    A container to store additional properties for each node (root, internal, or leaf)

    Attributes
    ----------
    tree_node : bonsai.bonsai_treeHelpers.TreeNode
        The Bonsai node associated with this extra data.
    topological_level : int | None
        Node level measured by topology, with leaves at level 0 and internal nodes increasing toward the root.
    geometric_level : float | None
        Node level measured by Bonsai edge length rather than edge count.
    identity : dict | None
        Label composition of annotated descendant leaves.
    n_leaves : int | None
        Number of annotated descendant leaves represented in identity.
    cell_ids : tuple[str, ...] | None
        Member cells, including unlabeled cells, for a leaf or a CellState clade.
    is_cellstate : bool | None
        True for a CellState leaf, False for a single-cell leaf, None for an internal node.
    n_labeled_cells : int | None
        Number of cells contributing to the identity of a CellState or clade.
    dendrogram_coords : tuple[float, float] | None
        2D coordinate in the ladderized dendrogram representation of the tree.
            - (x, y)
                - x: sum of tree edge lengths along the branch from root
                - y: vertical position in the dendrogram
    ordering_value : float | None
        The 1D global ordering value of the node in the Bonsai phylogenetic tree, with these potential versions:
            - bonsai tree distance to a specific node (e.g. root)
            - vertical distance in the dendrogram (e.g. nodes with fewer branches (more advanved) are placed higher)
            - computed from its descendents
    delta_deviation_from_parent : Mapping[str, float] | None
        Delta deviation scores for the incoming branch parent -> current node, indexed by reference node id
        (or by integer column index).
    branch_projection : pd.DataFrame | None
        Per-gene branch projection terms for the incoming branch parent (y) -> current node (z).
        Rows are indexed by reference node id (x), columns by gene (gene_names if provided, else integer
        gene index). Each cell holds the gene's contribution to the projection of (z - y) onto (x - z),
        i.e. (z_k - y_k)(x_k - z_k) / (x - z)^t(x - z), optionally divided by the branch length. Summing a
        row over genes recovers the full normalized projection scalar for that reference.
    other_props: dict | None
        Other non-essential properties
    """

    tree_node: TreeNode
    topological_level: int | None = None
    geometric_level: float | None = None
    identity: dict[str, float] | None = None
    n_leaves: int | None = None
    ordering_value: float | None = None
    dendrogram_coords: tuple[float, float] | None = None
    delta_deviation_from_parent: Mapping[str, float] | None = None
    delta_deviation_from_parent_smooth: Mapping[str, float] | None = None
    branch_projection: pd.DataFrame | None = None
    other_props: dict[str, Any] | None = None
    cell_ids: tuple[str, ...] | None = None
    n_labeled_cells: int | None = None
    is_cellstate: bool | None = None

    def __repr__(self) -> str:
        def _print_identity(identity: dict[str, float] | None, top_n: int = 3) -> str:
            if not identity:
                return "{}"
            top = sorted(identity.items(), key=lambda kv: -kv[1])[:top_n]
            parts = [f"({k},{round(v, 2)})" for k, v in top]
            if len(identity) > top_n:
                parts.append("...")
            return "[" + ", ".join(parts) + "]"

        def _print_dict_summary(value: Mapping | None) -> str:
            return "None" if value is None else f"dict(n={len(value)})"

        attrs = {
            "tree_node": f"TreeNode(nodeId={self.tree_node.nodeId!r})",
            "topological_level": self.topological_level,
            "geometric_level": self.geometric_level,
            "identity": _print_identity(self.identity, top_n=3),
            "n_leaves": self.n_leaves,
            "n_labeled_cells": self.n_labeled_cells,
            "is_cellstate": self.is_cellstate,
            "ordering_value": self.ordering_value,
            "dendrogram_coords": self.dendrogram_coords,
            "delta_deviation_from_parent": _print_dict_summary(
                self.delta_deviation_from_parent
            ),
            "delta_deviation_from_parent_smooth": _print_dict_summary(
                self.delta_deviation_from_parent
            ),
            "branch_projection": (
                "None"
                if self.branch_projection is None
                else f"DataFrame(shape={self.branch_projection.shape})"
            ),
            "other_props": self.other_props,
        }

        key_width = max(len(k) for k in attrs)
        value_width = max(len(str(v)) for v in attrs.values())
        top = f"┌{'─' * (key_width + 2)}┬{'─' * (value_width + 2)}┐"
        header = f"│ {'attribute'.ljust(key_width)} │ {'value'.ljust(value_width)} │"
        sep = f"├{'─' * (key_width + 2)}┼{'─' * (value_width + 2)}┤"
        rows = [
            f"│ {k.ljust(key_width)} │ {str(v).ljust(value_width)} │"
            for k, v in attrs.items()
        ]
        bottom = f"└{'─' * (key_width + 2)}┴{'─' * (value_width + 2)}┘"
        return "\n".join([top, header, sep, *rows, bottom])

    def compute_topological_level(
        self, node_data_children: list[TreeNodeExtraData]
    ) -> None:
        """
        Helper function to compute topological node level from the leaves (level = 0).
        Level increases toward the tree root. When child sub-trees have different
        heights, compute their root's level using the substree with max height.

        ┌── C
        A   ┌── E
        └── B
            └── D
        - Levels:
            - C = E = D = 0
            - B = 1
            - A = 2 = level(B) + 1
        """

        levels = [
            child_node_data.topological_level + 1
            for child_node_data in node_data_children
            if child_node_data.topological_level is not None
        ]
        if self.topological_level is not None:
            levels.append(self.topological_level)
        if levels:
            self.topological_level = max(levels)

    def compute_identity(self, node_data_children: list[TreeNodeExtraData]) -> None:
        """
        Helper function to compute node identity from its descendents (leaves).

        Weight each child by its annotated cells for CellState trees and by annotated
        leaves otherwise. Ladderization still uses the leaf count.
        """
        if not node_data_children:
            if not self.tree_node.isLeaf:
                raise ValueError(
                    f"node {self.tree_node.nodeId} has no child and it is not a leaf"
                )
            return

        n_leaves = 0
        weight_sum = 0
        identity_count: Counter = Counter()
        for child_node_data in node_data_children:
            c_n_leaves = child_node_data.n_leaves
            c_identity = child_node_data.identity
            if c_identity is None or not c_identity:
                continue
            if c_n_leaves is None:
                raise ValueError(
                    f"node {child_node_data.tree_node.nodeId} has identity {c_identity}, but it is not associated with any leaves."
                )
            n_leaves += c_n_leaves
            weight = child_node_data.n_labeled_cells
            if weight is None:
                weight = c_n_leaves
            weight_sum += weight
            identity_count.update({k: v * weight for k, v in c_identity.items()})
        self.n_leaves = n_leaves or None
        if self.cell_ids is not None:
            self.n_labeled_cells = weight_sum
        self.identity = (
            {k: v / weight_sum for k, v in identity_count.items()}
            if weight_sum
            else None
        )


def compute_bonsai_tree_dendrogram(
    tree: Tree,
    node_data_lookup: dict[str, TreeNodeExtraData],
    ladderize_by_annotated_leaves_only: bool = False,
) -> None:
    """
    Compute Bonsai dendrogram coordinates for every node.

    This replicates the dendrogram layout used by Bonsai Scout:
        - leaf y-values are evenly spaced after ladderized tree traversal
        - internal y-values are the mean y-values of their children
        - x-values are cumulative Bonsai tParent distances from the root, rescaled
          to the default dendrogram x-range

    Parameters
    ----------
    tree : bonsai.bonsai_treeHelpers.Tree
        Bonsai tree used to compute dendrogram coordinates.
    node_data_lookup : dict[str, TreeNodeExtraData]
        A map from TreeNode.nodeId to TreeNodeExtraData.
    ladderize_by_annotated_leaves_only : bool
        Whether to ladderize child branches by annotated descendant leaf counts
        stored in TreeNodeExtraData.n_leaves. If False, ladderize by all descendant
        leaves using TreeNode.dsLeafs.

    Returns
    -------
    None
        Dendrogram coordinates are stored in TreeNodeExtraData.dendrogram_coords.
    """
    # TODO: adapt Bonsai's branching flipping algorithms here
    xlims = (-0.95, 0.95)
    ylims = (-0.95, 0.95)

    if not ladderize_by_annotated_leaves_only:
        tree.root.get_ds_info_for_ladderize()

    def _get_child_weight(node: TreeNode) -> int:
        if ladderize_by_annotated_leaves_only:
            n_leaves = node_data_lookup[node.nodeId].n_leaves
            return n_leaves if n_leaves is not None else 0
        return int(node.dsLeafs)

    def _get_ladderized_leaves(node: TreeNode) -> list[TreeNode]:
        if node.isLeaf:
            return [node]
        leafs = []
        child_nodes = sorted(node.childNodes, key=_get_child_weight)
        for child_node in child_nodes:
            leafs += _get_ladderized_leaves(child_node)
        return leafs

    x_coords: dict[str, float] = {}
    y_coords: dict[str, float] = {}

    def _compute_x_coords(node: TreeNode, x: float = 0.0) -> None:
        x_coords[node.nodeId] = x
        for child_node in node.childNodes:
            _compute_x_coords(child_node, x + float(child_node.tParent))

    def _compute_y_coords(node: TreeNode) -> float:
        if node.isLeaf:
            return y_coords[node.nodeId]
        child_y_coords = [
            _compute_y_coords(child_node) for child_node in node.childNodes
        ]
        y_coords[node.nodeId] = float(np.mean(child_y_coords))
        return y_coords[node.nodeId]

    leafs = _get_ladderized_leaves(tree.root)
    leaf_y_coords = np.linspace(ylims[0], ylims[1], len(leafs))
    for leaf, y in zip(leafs, leaf_y_coords):
        y_coords[leaf.nodeId] = float(y)

    _compute_x_coords(tree.root)
    _compute_y_coords(tree.root)

    x_max = max(x_coords.values())
    for node_id, node_data in node_data_lookup.items():
        x = (
            x_coords[node_id] / (x_max / (xlims[1] - xlims[0])) + xlims[0]
            if x_max > 0
            else xlims[0]
        )
        node_data.dendrogram_coords = (x, y_coords[node_id])


def compute_node_ordering_value(
    tree: Tree,
    node_data_lookup: dict[str, TreeNodeExtraData],
    metric: Literal["bonsai_t_to_root", "dendrogram"] = "bonsai_t_to_root",
    aggregate_metric_from_leaves: bool = False,
) -> None:
    """
    Compute a 1D ordering value for each node.

    The ordering value is stored in TreeNodeExtraData.ordering_value and can be used
    later to order nodes within a level for visualization.

    Parameters
    ----------
    tree : bonsai.bonsai_treeHelpers.Tree
        Bonsai tree used to compute ordering values.
    node_data_lookup : dict[str, TreeNodeExtraData]
        A map from TreeNode.nodeId to TreeNodeExtraData.
    metric : {"bonsai_t_to_root", "dendrogram"}
        The metric used to compute ordering_value. Currently, "bonsai_t_to_root"
        computes Bonsai tree distance from the root using tParent edge lengths.
    aggregate_metric_from_leaves : bool
        Whether to compute internal node ordering values by aggregating leaf ordering
        values.
    """
    if aggregate_metric_from_leaves:
        raise NotImplementedError("no impl for subroutine aggregate metric from leaves")
    print(f"compute node ordering using metric {metric}")
    if metric == "bonsai_t_to_root":
        root_node: TreeNode = tree.root
        edge_df: pd.DataFrame = tree.get_edge_dataframe()
        G = nx.from_pandas_edgelist(
            df=edge_df, source="source", target="target", edge_attr="dist"
        )
        tree_dists_to_root = nx.shortest_path_length(
            G, source=root_node.nodeId, weight="dist"
        )
        for node_id, node_data in node_data_lookup.items():
            node_data.ordering_value = tree_dists_to_root.get(node_id, None)
    elif metric == "dendrogram":
        for node_id, node_data in node_data_lookup.items():
            node_data.ordering_value = (
                node_data.dendrogram_coords[1]
                if node_data.dendrogram_coords is not None
                else None
            )


def compute_node_ordering(
    node_data_lookup: dict[str, TreeNodeExtraData],
    level: int = -1,
    sort_by_identity_first: bool = True,
    ascending: bool = True,
) -> list[str]:
    """
    Compute node ordering globally or for one specific level based on
    TreeNodeExtraData.ordering_value.

    Parameters
    ----------
    node_data_lookup : dict[str, TreeNodeExtraData]
        A map from node id to TreeNodeExtraData with valid ordering_value
    level : int
        The level (from leaves) to compute the ordering. The default is -1, meaning all nodes in the tree.
    sort_by_identity_first : bool
        Whether to sort by the mean ordering_value of the identity before each node's ordering_value.
        Default is True, which might be helpful to group similar nodes. For example, let
                ┌── G (dog, n = 1)
            ┌── C (100% dog, 0% cat, n = 2)
            │   └── F (dog, n = 1)
            A (75% dog, 25% cat, n = 4)
            │   ┌── E (dog, n = 1)
            └── B (50% dog, 50% cat, n = 2)
                └── D (cat, n = 1)
            - Let v_X be the ordering value of node X
                - For the leaf level, if we sort by identity first, we first compute vmean_dog and vmean_cat
                    - vmean_dog = (v_G + v_F + v_E) / 3
                    - vmean_cat = v_D
                    - then suppose vmean_cat > vmean_dog, v_G > v_D > v_E > v_F, and we sort in ascending order
                        - the final order will be [v_F, v_E, v_G, v_D]
                - For other levels or all nodes, there will be fractional identity, so compute weighted identity mean.
                - For instance, for level 1
                    - vmean_dog = (v_C + 0.5 * v_B) / (1 + 0.5)
                    - vmean_cat = 0.5 * v_B / 0.5 = v_B

    ascending : bool
        Sort by increasing or decreasing ordering_value

    Returns
    -------
    node_ids_ordered : list[str]
        A list of ordered node ids
    """
    node_data_items = [
        (node_id, node_data)
        for node_id, node_data in node_data_lookup.items()
        if level == -1 or node_data.topological_level == level
    ]

    if sort_by_identity_first:
        identity_ordering_value_sum: defaultdict[str, float] = defaultdict(float)
        identity_weight_sum: defaultdict[str, float] = defaultdict(float)
        for _, node_data in node_data_items:
            if node_data.identity is None or node_data.ordering_value is None:
                continue
            for k, v in node_data.identity.items():
                identity_ordering_value_sum[k] += v * node_data.ordering_value
                identity_weight_sum[k] += v

        identity_ordering_value = {
            k: identity_ordering_value_sum[k] / identity_weight_sum[k]
            for k in identity_weight_sum
        }
        """
        Hierarchical node ordering:
        1. First sort by identity-weighted ordering value. Nodes with identity use
           (0, weighted_identity_ordering_value); nodes with no identity use (1, 0.0)
           and are pushed to the end when ascending=True.
        2. Within the same identity-ordering key, sort by node ordering_value. Nodes
           with no ordering_value use (1, 0.0) and are pushed after nodes with valid
           ordering_value.
        The resulting order is:
        [
            identity-ordered nodes with ordering_value,
            identity-ordered nodes without ordering_value,
            no-identity nodes with ordering_value,
            no-identity nodes without ordering_value,
        ]
        """
        node_data_items = sorted(
            node_data_items,
            key=lambda x: (
                (
                    0,
                    sum(
                        identity_ordering_value[k] * v
                        for k, v in x[1].identity.items()
                        if k in identity_ordering_value
                    ),
                )
                if x[1].identity is not None
                else (1, 0.0),
                (
                    0,
                    x[1].ordering_value,
                )
                if x[1].ordering_value is not None
                else (1, 0.0),
            ),
            reverse=not ascending,
        )
    else:
        node_data_items = sorted(
            node_data_items,
            key=lambda x: (
                (0, x[1].ordering_value)
                if x[1].ordering_value is not None
                else (1, 0.0)
            ),
            reverse=not ascending,
        )

    node_ids_ordered = [node_id for node_id, _ in node_data_items]

    return node_ids_ordered


def compute_tree_node_level_and_label(
    tree: Tree,
    node_level_type: Literal["topological", "geometric"],
    label_lookup_leaves: dict[str, str] | None = None,
    *,
    cell_to_leaf: Mapping[str, str] | pd.Series | None = None,
    cell_labels: Mapping[str, str] | pd.Series | None = None,
) -> dict[str, TreeNodeExtraData]:
    """
    Compute the tree topology/geometric level and label of each node.
    - tree is likely imbalanced, so resolve level with the deepest substree.
        ┌── C
        A   ┌── E
        └── B
            └── D
        - Levels:
            - C = E = D = 0
            - B = 1
            - A = 2 = level(B) + 1
    - for label, assuming only leaves have labels, compute descendent identity composition for internal nodes, such as:
        A (75% dog, 25% cat, n = 4)
        ├── B (100% dog, n = 1) ── C (dog, n = 1)
        ├── D (dog, n = 1)
        │   ┌── F (dog, n = 1)
        └── E (50% dog, 50% cat, n = 2)
            └── G (cat, n = 1)
    - if label_lookup_leaves is provided, leaves missing from it are treated as unknown and are excluded from internal
      identity and n_leaves aggregation.
    - to be implemented: a better version might also consider edge length, make node level geometric
    Steps:
    1. do DFS to order the computation
        - for instance, for the example above, create a stack [D, E, B ,C, A]
    2. resolve the label and level of each node

    Parameters
    ----------
    tree : bonsai.bonsai_treeHelpers.Tree
        Bonsai tree defined in bonsai.bonsai_treeHelpers (e.g. reconstructed using loadReconstructedTreeAndData)
    cell_to_leaf : mapping or Series, optional
        Cell ID to CellState leaf ID, e.g. column 1 of cell_id_to_cs_id.csv
        indexed by column 0. Each lookup[node_id].cell_ids includes all cells
        below that node. In a mixed tree, map each single cell to itself or
        include its leaf ID in cell_labels and omit it from cell_to_leaf.
        A one-member group with a separate leaf ID is still a CellState.
    cell_labels : mapping or Series, optional
        Cell type indexed by cell ID. Use with cell_to_leaf in place of
        label_lookup_leaves. Missing labels are excluded from proportions.

    Returns
    -------
    node_data_lookup : dict
    a map: TreeNode.nodeId → TreeNodeExtraData
    """
    if node_level_type == "geometric":
        raise NotImplementedError(f"no impl for subroutine {node_level_type}")
    if cell_labels is not None and cell_to_leaf is None:
        raise ValueError("cell_labels requires cell_to_leaf")
    members: dict[str, list[str]] = defaultdict(list)
    membership = pd.Series(dtype=str)
    if cell_to_leaf is not None:
        if label_lookup_leaves is not None:
            raise ValueError(
                "use cell_labels instead of label_lookup_leaves with cell_to_leaf"
            )
        membership = pd.Series(cell_to_leaf)
        if not membership.index.is_unique or membership.isna().any():
            raise ValueError("each cell must map to one leaf")
        if isinstance(cell_labels, pd.Series) and not cell_labels.index.is_unique:
            raise ValueError("cell_labels must have unique cell IDs")
        for cell, leaf in membership.items():
            members[leaf].append(cell)
    node_data_lookup: dict[str, TreeNodeExtraData] = {}

    print("compute depth-first ordering of nodes")
    root_node: TreeNode = tree.root
    print(f"root node {root_node.nodeId}")
    stack: list[TreeNode] = [root_node]
    compute_order: list[TreeNode] = []
    while stack:
        node: TreeNode = stack.pop()
        compute_order.append(node)
        node_data: TreeNodeExtraData | None = None
        if node.isLeaf and cell_to_leaf is not None:
            if node.nodeId in members:
                cells = tuple(members[node.nodeId])
            elif node.nodeId in membership.index:
                raise ValueError(
                    f"cell {node.nodeId!r} is also assigned to a CellState"
                )
            elif cell_labels is not None and node.nodeId in cell_labels:
                cells = (node.nodeId,)
            else:
                raise ValueError(f"missing member cells for leaf {node.nodeId!r}")
            counts = Counter(
                label
                for cell in cells
                if cell_labels is not None and pd.notna(label := cell_labels.get(cell))
            )
            total = counts.total()
            node_data = TreeNodeExtraData(
                tree_node=node,
                topological_level=0,
                cell_ids=cells,
                is_cellstate=cells != (node.nodeId,),
                n_labeled_cells=total,
                n_leaves=1 if total else None,
                identity={k: v / total for k, v in counts.items()} if total else None,
            )
        elif node.isLeaf:
            # if is leaf, assign valid label and level
            node_label = (
                label_lookup_leaves[node.nodeId]
                if label_lookup_leaves is not None
                and node.nodeId in label_lookup_leaves
                else None
            )
            node_data = TreeNodeExtraData(
                tree_node=node,
                topological_level=0,
                geometric_level=0.0 if node_level_type == "geometric" else None,
                identity={node_label: 1.0} if node_label is not None else None,
                is_cellstate=False,
                cell_ids=(node.nodeId,),
                n_leaves=1,
            )
        else:
            node_data = TreeNodeExtraData(tree_node=node)
        node_data_lookup[node.nodeId] = node_data

        stack.extend(node.childNodes)

    print("compute node level and label")
    for node in tqdm(reversed(compute_order)):
        node_data = node_data_lookup[node.nodeId]
        assert node_data is not None, f"node {node.nodeId} has no associated data"
        node_data_children = [
            node_data_lookup[child_node.nodeId] for child_node in node.childNodes
        ]
        if cell_to_leaf is not None and node_data_children:
            node_data.cell_ids = tuple(
                cell for child in node_data_children for cell in child.cell_ids or ()
            )
        if label_lookup_leaves is not None or cell_to_leaf is not None:
            node_data.compute_identity(node_data_children=node_data_children)
        if node_level_type == "topological":
            node_data.compute_topological_level(node_data_children=node_data_children)

    return node_data_lookup


def get_pdists_on_tree_by_level(
    tree: Tree,
    node_data_lookup: dict[str, TreeNodeExtraData],
    dist_type: Literal["bonsai_t", "euclidean"] = "bonsai_t",
    level: int = 0,
    bonsai_output_folder=None,
) -> tuple[np.ndarray, list[str]]:
    """
    Compute pairwise distances on the Bonsai tree for nodes at one topological level.

    Parameters
    ----------
    tree : bonsai.bonsai_treeHelpers.Tree
        Bonsai tree used to compute shortest-path distances.
    node_data_lookup : dict[str, TreeNodeExtraData]
        A map from TreeNode.nodeId to TreeNodeExtraData with valid topological_level.
    dist_type : {"bonsai_t", "euclidean"}
        The edge weight used for shortest-path distances:
            - "bonsai_t": use Bonsai tParent edge lengths
            - "euclidean": use the posterior distance between the two nodes of each edge,
              squared Euclidean distance between posterior node coordinates plus the
              posterior variance of their difference (see bonsai_lib.get_pdists_posterior)
    level : int
        The topological level from leaves used to select nodes.
    bonsai_output_folder
        Final Bonsai output folder (Python or C++ Bonsai), read by pybonsai.
        Required for dist_type "euclidean".

    Returns
    -------
    dists : np.ndarray
        Pairwise distances in scipy condensed pdist format.
    node_ids : list[str]
        Node ids corresponding to the order used in dists.
    """
    node_ids = [
        node_id
        for node_id, node_data in node_data_lookup.items()
        if level == -1 or node_data.topological_level == level
    ]
    edge_df: pd.DataFrame = tree.get_edge_dataframe()
    node_id_to_ind = {node_id: i for i, node_id in enumerate(node_data_lookup)}
    edge_sources = [str(x) for x in edge_df["source"].to_list()]
    edge_targets = [str(x) for x in edge_df["target"].to_list()]
    cols = np.array([node_id_to_ind[node_id] for node_id in edge_sources], dtype=int)
    rows = np.array([node_id_to_ind[node_id] for node_id in edge_targets], dtype=int)

    if dist_type == "bonsai_t":
        weights = edge_df["dist"].to_numpy(dtype=float)
    elif dist_type == "euclidean":
        if bonsai_output_folder is None:
            raise ValueError(
                "bonsai_output_folder is required for euclidean tree distances."
            )
        output = _load_bonsai_output(bonsai_output_folder)
        weights_list = []
        for src, tgt in zip(edge_sources, edge_targets):
            weights_list.append(output.posterior_distance(src, tgt))
        weights = np.array(weights_list, dtype=float)

    cols_complete = np.concatenate((cols, rows))
    rows_complete = np.concatenate((rows, cols))
    weights_complete = np.concatenate((weights, weights))
    distance_csr = csr_matrix(
        (weights_complete, (rows_complete, cols_complete)),
        shape=(len(node_id_to_ind), len(node_id_to_ind)),
    )
    indices = [node_id_to_ind[node_id] for node_id in node_ids]
    dists = squareform(
        shortest_path(
            distance_csr,
            method="auto",
            directed=False,
            return_predecessors=False,
            unweighted=False,
            overwrite=False,
            indices=indices,
        )[:, indices],
        checks=False,
    )
    return dists, node_ids


def get_pdists_embedding_by_level(
    node_data_lookup: dict[str, TreeNodeExtraData],
    bonsai_output_folder,
    level: int = 0,
) -> tuple[np.ndarray, list[str]]:
    """
    Compute straight-line pairwise distances for nodes at one topological level.

    Distances are posterior distances: squared Euclidean distances between posterior
    node coordinates, normalized by the number of dimensions, plus the posterior
    variance of their difference (see bonsai_lib.get_pdists_posterior).

    Parameters
    ----------
    node_data_lookup : dict[str, TreeNodeExtraData]
        A map from TreeNode.nodeId to TreeNodeExtraData with valid topological_level.
    bonsai_output_folder
        Final Bonsai output folder (Python or C++ Bonsai), read by pybonsai.
    level : int
        The topological level from leaves used to select nodes.

    Returns
    -------
    dists : np.ndarray
        Pairwise distances in scipy condensed pdist format.
    node_ids : list[str]
        Node ids corresponding to the order used in dists.
    """
    node_ids = [
        node_id
        for node_id, node_data in node_data_lookup.items()
        if level == -1 or node_data.topological_level == level
    ]
    dists = get_pdists_posterior(bonsai_output_folder, node_ids)
    return dists, node_ids


class _DeltaDeviationRow(Mapping[str, float]):
    """
    Read-only dict-like view over a single row of a shared ΔD matrix.

    Indexing accepts either:
        - str: reference node id  -> ΔD for that reference
        - int: positional column  -> ΔD for the i-th reference
    """

    __slots__ = ("_ref_ids", "_ref_index", "_row")

    _row: np.ndarray
    _ref_ids: list[str]
    _ref_index: dict[str, int]

    def __init__(
        self,
        row: np.ndarray,
        ref_ids: list[str],
        ref_index: dict[str, int],
    ) -> None:
        self._row = row
        self._ref_ids = ref_ids
        self._ref_index = ref_index

    def __getitem__(self, key: str | int) -> float:
        if isinstance(key, (int, np.integer)):
            try:
                return float(self._row[key])
            except IndexError as e:
                raise KeyError(key) from e
        return float(self._row[self._ref_index[key]])

    def __iter__(self) -> Iterator[str]:
        return iter(self._ref_ids)

    def __len__(self) -> int:
        return len(self._ref_ids)

    def to_array(self) -> np.ndarray:
        """Return the underlying row as a numpy view into the shared ΔD matrix."""
        return self._row


def _branch_lengths(branch_nodes: list[tuple[str, TreeNode, TreeNode]]) -> np.ndarray:
    """
    Bonsai tParent per parent->child branch, for normalizing per-branch quantities.

    A zero-length branch is NaN rather than 0.0: it cannot be normalized, and NaN keeps
    the outcome the same for every branch quantity instead of yielding +/-inf for a non-
    zero numerator and NaN for a zero one.
    """
    t_parents = np.asarray([float(c.tParent) for _, c, _ in branch_nodes], dtype=float)
    t_parents[t_parents == 0.0] = np.nan
    return t_parents


def compute_branch_projection(
    node_data_lookup: dict[str, TreeNodeExtraData],
    reference_node_ids: list[str] | None = None,
    normalize_by_branch_length: bool = True,
    gene_names: list[str] | None = None,
):
    """
    Compute branch projection towards reference cells.

    An example triplet of a parent (y), child (z), and reference node (x):
        y ─── z
         ⋱  ⋰
           x
    - Project (z - y) onto (x - z)
        - (z - y)^t(x - z) / (x - z)^t(x - z)
        - Optionally, normalize by branch length, (z - y)^t(x - z) / branch_length_yz / (x - z)^t(x - z)
        - For each projection, (z - y)^t(x - z) = ΔG1_yz * ΔG1_zx + ᳟ +  ΔGp_yz * ΔGp_zx,
          so a crude way to check if a gene contributes to convergence is to see if ΔGk_yz * ΔGk_zx is positive and large
    """

    # if reference node ids provided, use as is, otherwise use all node data map's keys
    ref_ids = (
        list(node_data_lookup)
        if reference_node_ids is None
        else list(reference_node_ids)
    )

    # from the node data map, we obtain tuple (child node id, child node object, parent node object)
    branch_nodes: list[tuple[str, TreeNode, TreeNode]] = [
        (nid, nd.tree_node, nd.tree_node.parentNode)
        for nid, nd in node_data_lookup.items()
        if not nd.tree_node.isRoot and nd.tree_node.parentNode is not None
    ]

    # reset branch_projection
    for nd in node_data_lookup.values():
        nd.branch_projection = None

    inv_sqrt_d = 1.0 / np.sqrt(len(branch_nodes[0][1].ltqsAIRoot))
    Z = (
        np.stack([np.asarray(z.ltqsAIRoot, dtype=float) for _, z, _ in branch_nodes])
        * inv_sqrt_d
    )
    Y = (
        np.stack([np.asarray(y.ltqsAIRoot, dtype=float) for _, _, y in branch_nodes])
        * inv_sqrt_d
    )
    X = (
        np.stack(
            [
                np.asarray(node_data_lookup[rid].tree_node.ltqsAIRoot, dtype=float)
                for rid in ref_ids
            ]
        )
        * inv_sqrt_d
    )

    V = Z - Y

    print(
        f"compute branch projection for {len(branch_nodes)} branches × {len(ref_ids)} refs"
    )
    t_parents: np.ndarray | None = None
    if normalize_by_branch_length:
        print("normalize branch projection by branch length")
        t_parents = _branch_lengths(branch_nodes)

    # built once and shared: Index is immutable, and this avoids rebuilding the labels
    # for every branch
    row_labels = pd.Index(ref_ids)
    col_labels = None if gene_names is None else pd.Index(gene_names)

    for i, (nid, _, _) in enumerate(branch_nodes):
        diff_xz = X - Z[i]
        numerator = diff_xz * V[i]
        denominator = np.einsum("ij,ij->i", diff_xz, diff_xz)

        zero_denominator = np.where(denominator == 0.0, np.nan, denominator)
        terms = numerator / zero_denominator[:, None]
        if t_parents is not None:
            terms = terms / t_parents[i]

        node_data_lookup[nid].branch_projection = pd.DataFrame(
            terms, index=row_labels, columns=col_labels
        )


# Node filter function, need to be refactor after having a better container of nodes in the future
def select_nodes(
    node_data_lookup: dict[str, TreeNodeExtraData],
    attribute: str | None = "branch_projection",
    identity: list[str] | None = None,
    min_identity_threshold: float = 0.0,
    min_global_mean_delta_deviation_threshold: float | None = None,
) -> set[str]:
    """
    Select the nodes matching one or more criteria and return their node ids.

    Parameters
    ----------
    node_data_lookup : dict[str, TreeNodeExtraData]
        A map from TreeNode.nodeId to TreeNodeExtraData.
    attribute : str | None
        Main filter attribute; only nodes where it is populated are considered. Pass
        None to consider every node.
    identity : list[str] | None
        Node identity (TreeNodeExtraData.identity) filter
    min_identity_threshold : float
        Nodes whose TreeNodeExtraData.identity summed over the requested labels is
        >= min_identity_threshold will be kept. The default 0.0 keeps every node
        carrying at least one of them.
    min_global_mean_delta_deviation_threshold : float | None
        Nodes with global delta deviation values >=
        min_global_mean_delta_deviation_threshold will be kept, the score being the
        mean of ΔD over all stored reference nodes.

    Returns
    -------
    keep : set[str]
        Node ids matching the criteria.
    """
    if not node_data_lookup:
        return set()

    if attribute is None:
        keep = set(node_data_lookup)
    else:
        keep = {
            nid
            for nid, nd in node_data_lookup.items()
            if getattr(nd, attribute, None) is not None
        }
        if not keep:
            raise ValueError(
                f"no node has {attribute!r} set; run the compute step that populates "
                "it, or pass attribute=None to select over all nodes"
            )

    if identity is not None:
        labelled = {
            nid: ident for nid in keep if (ident := node_data_lookup[nid].identity)
        }
        if not labelled:
            raise ValueError(
                "identity requires TreeNodeExtraData.identity; run "
                "compute_tree_node_level_and_label with label_lookup_leaves first"
            )
        available = {label for ident in labelled.values() for label in ident}
        unknown = sorted(set(identity) - available)
        if unknown:
            raise ValueError(
                f"unknown identity label(s) {unknown}; available: {sorted(available)}"
            )
        # summed over the requested labels, so a list is thresholded jointly: e.g.
        # ["pgc", "endo"] at 0.8 keeps nodes that are >= 80% pgc-or-endo combined
        keep &= {
            nid
            for nid, ident in labelled.items()
            if (total := sum(ident.get(label, 0.0) for label in identity)) > 0.0
            and total >= min_identity_threshold
        }

    if min_global_mean_delta_deviation_threshold is not None:
        if all(
            nd.delta_deviation_from_parent is None for nd in node_data_lookup.values()
        ):
            raise ValueError(
                "min_global_mean_delta_deviation_threshold requires "
                "delta_deviation_from_parent; run compute_delta_deviation_from_parent "
                "first"
            )
        scores = aggregate_delta_deviation_from_parent(node_data_lookup, method="mean")
        keep &= {
            nid
            for nid, score in scores.items()
            if score >= min_global_mean_delta_deviation_threshold
        }

    return keep


def _irrelevant_reference_mask(
    node_data_lookup: Mapping[str, TreeNodeExtraData],
    branch_ids: list[str],
    ref_ids: list[str],
) -> np.ndarray:
    """
    Branch-reference pairs whose ΔD does not measure convergence (see
    compute_delta_deviation_from_parent). For a branch y→z and a reference x:
        - x is z or a descendant of z: the branch lies on the tree path from the root to
          x, and ΔD = D_{xz} - D_{xy} + 2 d(y, z), positive without any convergence
        - x is y or an ancestor of y

    Parameters
    ----------
    node_data_lookup : Mapping[str, TreeNodeExtraData]
        Map from node id to TreeNodeExtraData.
    branch_ids : list[str]
        Child node id z of every branch, one row each.
    ref_ids : list[str]
        Reference node ids, one column each.

    Returns
    -------
    mask : np.ndarray
        Boolean array (branches x references), True where the pair is irrelevant.
    """
    row_of = {nid: i for i, nid in enumerate(branch_ids)}
    mask = np.zeros((len(branch_ids), len(ref_ids)), dtype=bool)
    for j, ref_id in enumerate(ref_ids):
        ref_node = node_data_lookup[ref_id].tree_node
        # x is z or below z: the branches from x up to the root
        node = ref_node
        while node.parentNode is not None:
            if node.nodeId in row_of:
                mask[row_of[node.nodeId], j] = True
            node = node.parentNode
        # x is y or above y: the branches below x
        stack = list(ref_node.childNodes)
        while stack:
            node = stack.pop()
            if node.nodeId in row_of:
                mask[row_of[node.nodeId], j] = True
            stack.extend(node.childNodes)
    return mask


def compute_delta_deviation_from_parent(
    node_data_lookup: dict[str, TreeNodeExtraData],
    reference_node_ids: list[str] | None = None,
    normalize_by_branch_length: bool = True,
    bonsai_output_folder=None,
    mask_irelevent_reference_nodes: bool = False,
) -> None:
    """
    Compute delta deviation scores ΔD for every parent→child branch against every
    reference node.

    An example triplet of a parent (y), child (z), and reference node (x):
        y ─── z
         ⋱  ⋰
           x
    - D_{xy} = tree_d(x, y) - d(x, y)
        - d(x, y): posterior distance between node x and y, the squared euclidean distance between
          their posterior means plus the posterior variance of their difference (see bonsai_lib.get_pdists_posterior)
        - tree_d(x, y): d summed over the branches of the tree path between node x and y (node x ⎯ closest common ancestor between x and y ⎯ node y)
    - D_{xz} - D_{xy} = [tree_d(x, z) - d(x, z)] - [tree_d(x, y) - d(x, y)]
                      = d(y, z) (the difference between tree paths x⇔z and x⇔y) - d(x, z) + d(x, y)
    - without the variance terms one can show that D_{xz} - D_{xy} = 2(x - y)^t(z - y) ∝ cos(θ_xyz)
        - D_{xz} - D_{xy} = ‖z - y‖^2 - ‖x - z‖^2 + ‖x - y‖^2
                          = (z - y)^t(z - y) - (x - z)^t(x - z) + (x - y)^t(x - y)
                          = z^tz - 2y^tz + y^ty - x^tx + 2x^tz - z^tz + x^tx - 2x^ty + y^ty
                          = 2(y^ty - y^tz + x^tz - x^ty)
                          = 2(x - y)^t(z - y)
        - This means a more positive value corresponds to a smaller angle between vector (x - y) and (z - y),
            indicating a stronger convergence between x and z.
    - optionally, normalize (D_{xz} - D_{xy}) by the branch length between y and z
    - this function computes all requested branch-reference pairs. For downstream
      score aggregation, we should probably mask reference nodes that are the parent y, the child z, descendants of z, or ancestors of y.
        - x = z → D_{xz} - D_{xy} = 2 d(y, z), positive artifact
        - x = y → D_{xz} - D_{xy} = 0, 0 artifact
        - x being a descendant of z or an ancestor of y, which could potentially detect cycles (e.g. x loop back to z despite being descendant of z)
            - out of scope for now

    Steps:
        1. d(y, z) of every branch i between the parent yi and child zi, a 1d array with n elements
        2. d(x, node) between every node and every reference node xj, a N by m matrix
        3. ΔD[i, j] (delta deviation for branch i with respect to reference node j) = d(yi, zi) - d(xj, zi) + d(xj, yi)
        4. finally get a n by m matrix ΔD

    Parameters
    ----------
    node_data_lookup : dict[str, TreeNodeExtraData]
        Map from node id to TreeNodeExtraData. Each tree_node must expose
        nodeId, parentNode, tParent.
    reference_node_ids : list[str] | None
        Reference nodes used as columns (the "x" in ΔD). If None, all nodes in
        node_data_lookup are used (asymmetric N × N matrix).
    normalize_by_branch_length : bool
        If True, divide row i by tParent of branch i.
    bonsai_output_folder
        Final Bonsai output folder (Python or C++ Bonsai), read by pybonsai. Required.
    mask_irelevent_reference_nodes : bool
        If True, ΔD of the irrelevant branch-reference pairs listed above (x = z, x = y,
        x a descendant of z or an ancestor of y) is stored as nan.
        smoothen_delta_deviation and aggregate_delta_deviation_from_parent skip nan;
        accumulate_delta_deviation_scores_along_lineage does not.
    """
    if bonsai_output_folder is None:
        raise ValueError("bonsai_output_folder is required for delta deviation scores.")
    # if reference node ids provided, use as is, otherwise use all node data map's keys
    ref_ids = (
        list(node_data_lookup)
        if reference_node_ids is None
        else list(reference_node_ids)
    )
    ref_index = {rid: i for i, rid in enumerate(ref_ids)}

    # from the node data map, we obtain tuple (child node id, child node object, parent node object)
    branch_nodes: list[tuple[str, TreeNode, TreeNode]] = [
        (nid, nd.tree_node, nd.tree_node.parentNode)
        for nid, nd in node_data_lookup.items()
        if nd.tree_node.parentNode is not None
    ]

    # reset delta deviation
    for nd in node_data_lookup.values():
        nd.delta_deviation_from_parent = None

    print(f"compute deviations for {len(branch_nodes)} branches × {len(ref_ids)} refs")
    if not branch_nodes:
        return

    output = _load_bonsai_output(bonsai_output_folder)
    branch_d = np.array(
        [output.posterior_distance(y.nodeId, z.nodeId) for _, z, y in branch_nodes],
        dtype=float,
    )
    node_index = {nid: i for i, nid in enumerate(node_data_lookup)}
    ref_d = np.array(
        [
            [output.posterior_distance(rid, nid) for rid in ref_ids]
            for nid in node_data_lookup
        ],
        dtype=float,
    )
    z_rows = [node_index[nid] for nid, _, _ in branch_nodes]
    y_rows = [node_index[y.nodeId] for _, _, y in branch_nodes]

    delta_d = branch_d[:, None] - ref_d[z_rows] + ref_d[y_rows]

    if mask_irelevent_reference_nodes:
        delta_d[
            _irrelevant_reference_mask(
                node_data_lookup, [nid for nid, _, _ in branch_nodes], ref_ids
            )
        ] = np.nan

    if normalize_by_branch_length:
        print("normalize delta deviation by branch length")
        delta_d /= _branch_lengths(branch_nodes)[:, None]

    for i, (nid, _, _) in enumerate(branch_nodes):
        node_data_lookup[nid].delta_deviation_from_parent = _DeltaDeviationRow(
            delta_d[i], ref_ids, ref_index
        )


def smoothen_delta_deviation(
    node_data_lookup: dict[str, TreeNodeExtraData],
    reference_node_ids: list[str] | None = None,
    tau: float = 1.0,
    cutoff_multiplier: float = 3.0,
    normalize: bool = True,
) -> None:
    """
    Compute smoothed ΔD using expoential kernel.

    For branch b, child node j: i→j with parent i and children δ(i) = {descendents}:
        - Smoothed branch ΔD'(j) = ∑_parents ΔD(p)*exp(-d(p)/τ) + ∑_children ΔD(c)*exp(-d(c)/τ)
          for distance d from midpoint, c∈δ(i)
        - If normalize == True: divide each branch by ∑exp(-d(i)/τ) for all nodes i in the sum

    Parameters
    ----------
    node_data_lookup: dict[str, TreeNodeExtraData]
       Map from TreeNodel.nodeId to TreeNodeExtraData
    reference_node_ids: list[str] | None = None
       List of reference nodes used in computing delta-deviation scores (tyically one)
    tau: float = 1.0
       Exponential kernel length
    cutoff_multiplier: float = 3.0
       Cutoff distance for calculating exponential weights to reduce compute time
    normalize: bool = True
       Set to true to divide smoothed delta deviations by total weight (accounting
           for density of children

    Returns
    -------
    None
        Smoothed delta deviations are stored in TreeNodeExtraData.delta_deviation_from_parent_smooth
    """

    def expweight(t: float) -> float:
        return float(np.exp(-t / tau))

    branches = [
        (nid, nd)
        for nid, nd in node_data_lookup.items()
        if nd.delta_deviation_from_parent is not None
    ]
    for nd in node_data_lookup.values():
        nd.delta_deviation_from_parent_smooth = None
    if not branches:
        return

    stored_ref_ids = list(
        cast(_DeltaDeviationRow, branches[0][1].delta_deviation_from_parent)
    )
    if reference_node_ids is None:
        ref_ids = stored_ref_ids
        col_sel = np.arange(len(stored_ref_ids))
    else:
        pos = {r: i for i, r in enumerate(stored_ref_ids)}
        missing = [r for r in reference_node_ids if r not in pos]
        if missing:
            raise KeyError(
                f"references not in delta_deviation_from_parent: {missing[:5]}"
            )
        ref_ids = list(reference_node_ids)
        col_sel = np.array([pos[r] for r in ref_ids], dtype=int)
    ref_index = {r: i for i, r in enumerate(ref_ids)}

    branch_ids = [nid for nid, _ in branches]
    row_of = {nid: i for i, nid in enumerate(branch_ids)}
    delta_mat = np.stack(
        [
            np.asarray(
                cast(_DeltaDeviationRow, nd.delta_deviation_from_parent).to_array(),
                dtype=float,
            )[col_sel]
            for _, nd in branches
        ]
    )

    tparent = {
        nid: float(node_data_lookup[nid].tree_node.tParent or 0.0)
        for nid in node_data_lookup
    }
    parent_ = {
        nid: (
            node_data_lookup[nid].tree_node.parentNode.nodeId
            if node_data_lookup[nid].tree_node.parentNode is not None
            else None
        )
        for nid in node_data_lookup
    }
    children_ = {
        nid: [c.nodeId for c in node_data_lookup[nid].tree_node.childNodes]
        for nid in node_data_lookup
    }
    cutoff = cutoff_multiplier * tau

    def ancestor_chain(nid: str) -> list[tuple[str, float]]:
        cum = 0.5 * tparent[nid]
        chain: list[tuple[str, float]] = []
        cur = parent_[nid]
        while cur is not None and cum < cutoff:
            cum += 0.5 * tparent[cur]
            if cum >= cutoff:
                break
            chain.append((cur, cum))
            cum += 0.5 * tparent[cur]
            cur = parent_[cur]
        return chain

    def descendant_chain(nid: str) -> list[tuple[str, float]]:
        frontier = [(cid, 0.5 * tparent[nid]) for cid in children_[nid]]
        result: list[tuple[str, float]] = []
        while frontier:
            next_frontier: list[tuple[str, float]] = []
            for cid, dist_to_top in frontier:
                dist_to_mid = dist_to_top + 0.5 * tparent[cid]
                if dist_to_mid >= cutoff:
                    continue
                result.append((cid, dist_to_mid))
                dist_to_bottom = dist_to_top + tparent[cid]
                for gc in children_[cid]:
                    next_frontier.append((gc, dist_to_bottom))
            frontier = next_frontier
        return result

    # nan values are skipped
    valid = ~np.isnan(delta_mat)
    np.copyto(delta_mat, 0.0, where=~valid)

    smoothed = delta_mat.copy()
    weight_sum = valid.astype(float)
    for i, nid in enumerate(branch_ids):
        for neighbor_id, d in ancestor_chain(nid) + descendant_chain(nid):
            j = row_of.get(neighbor_id)
            if j is None:
                continue
            w = expweight(d)
            smoothed[i] += w * delta_mat[j]
            weight_sum[i] += w * valid[j]
    # nothing valid anywhere in the neighborhood, including the branch itself
    smoothed[weight_sum == 0.0] = np.nan
    if normalize:
        smoothed = np.divide(smoothed, weight_sum, out=smoothed, where=weight_sum > 0.0)

    for i, nid in enumerate(branch_ids):
        node_data_lookup[nid].delta_deviation_from_parent_smooth = _DeltaDeviationRow(
            smoothed[i], ref_ids, ref_index
        )


def aggregate_delta_deviation_from_parent(
    node_data_lookup: dict[str, TreeNodeExtraData],
    method: Literal["sum", "abs_sum", "mean", "abs_mean"] = "sum",
    axis: Literal["reference", "children", "parent"] = "reference",
    target_node_ids: list[str] | None = None,
    mask_irelevent_reference_nodes: bool = False,
    smoothed: bool = False,
) -> dict[str, float]:
    """
    Aggregate delta deviation scores ΔD for each branch.

    For a parent→child branch y→z, ΔD[y→z, x] (computed by
    compute_delta_deviation_from_parent) gives a score per reference node x.
    With axis="reference", this function collapses that per-reference row to a
    single score per branch, so each branch can be visualized as one color
    (e.g. on the Bonsai tree, by coloring the downstream/child node z).

    Parameters
    ----------
    node_data_lookup : dict[str, TreeNodeExtraData]
        A map from TreeNode.nodeId to TreeNodeExtraData with delta_deviation_from_parent
        populated by compute_delta_deviation_from_parent.
    method : {"sum", "abs_sum", "mean", "abs_mean"}
        Aggregation across reference nodes:
            - "sum": Σ ΔD (signed; captures directional convergence but positive
              and negative values can cancel)
            - "abs_sum": Σ |ΔD| (avoids cancellation)
            - "mean": mean of ΔD over reference nodes
            - "abs_mean": mean of |ΔD| over reference nodes
    axis : {"reference", "children", "parent"}
        Which dimension to aggregate over:
            - "reference": aggregate each branch across reference nodes x
            - "children": aggregate branches by child nodes z; not implemented yet
            - "parent": aggregate branches by parent nodes y; not implemented yet
    target_node_ids : list[str] | None
        Reference node ids to aggregate over when axis="reference". If None,
        aggregate over all reference nodes stored in delta_deviation_from_parent.
    mask_irelevent_reference_nodes : bool
        If True, exclude irrelevant references before aggregation:
            - x = z (the child) → ΔD = 2‖z - y‖^2 (positive artifact)
            - x = y (the parent) → ΔD = 0 (zero artifact)
            - x descendant of z or ancestor of y (potential cycle artifacts)
        Smoothed ΔD already carries these artifacts from neighboring branches unless
        compute_delta_deviation_from_parent was run with the same option.
    smoothed: bool
        If True, agglomerate using smoothed ΔD scores

    Returns
    -------
    aggregated_scores : dict[str, float]
        A map from the branch's downstream/child node id to the aggregated ΔD
        score. Keys are the same as keys in node_data_lookup, restricted to
        non-root nodes whose delta_deviation_from_parent is set.
    """
    if smoothed and all(
        nd.delta_deviation_from_parent_smooth is None
        for nd in node_data_lookup.values()
    ):
        smoothed = False
        print("No smoothed values found. Using unsmoothed values")

    branches: list[tuple[str, TreeNodeExtraData]] = [
        (nid, nd)
        for nid, nd in node_data_lookup.items()
        if nd.delta_deviation_from_parent is not None
    ]
    if not branches:
        return {}

    # branches x references, True where the reference is irrelevant for the branch
    irrelevant: np.ndarray | None = None
    if mask_irelevent_reference_nodes:
        irrelevant = _irrelevant_reference_mask(
            node_data_lookup,
            [nid for nid, _ in branches],
            list(cast(_DeltaDeviationRow, branches[0][1].delta_deviation_from_parent))
            if target_node_ids is None
            else list(target_node_ids),
        )

    def _get_delta_deviation_matrix() -> np.ndarray:

        if smoothed:
            return np.stack(
                [
                    cast(
                        _DeltaDeviationRow, nd.delta_deviation_from_parent_smooth
                    ).to_array()
                    for _, nd in branches
                ]
            )
        else:
            return np.stack(
                [
                    cast(_DeltaDeviationRow, nd.delta_deviation_from_parent).to_array()
                    for _, nd in branches
                ]
            )

    if axis in ("children", "parent"):
        _get_delta_deviation_matrix()
        raise NotImplementedError(
            f"no impl for subroutine aggregate delta deviation by {axis}"
        )

    aggregated_scores = {}
    for i, (nid, nd) in enumerate(branches):
        delta_deviation_row = cast(
            _DeltaDeviationRow,
            nd.delta_deviation_from_parent_smooth
            if smoothed
            else nd.delta_deviation_from_parent,
        )
        values = (
            delta_deviation_row.to_array()
            if target_node_ids is None
            else np.array(
                [
                    delta_deviation_row[target_node_id]
                    for target_node_id in target_node_ids
                ],
                dtype=float,
            )
        )
        if irrelevant is not None:
            values = values[~irrelevant[i]]
        if method.startswith("abs"):
            values = np.abs(values)
        # nan values are skipped
        values = values[~np.isnan(values)]
        if values.size == 0:
            aggregated_scores[nid] = float("nan")
            continue
        score = values.sum() if method in ("sum", "abs_sum") else values.mean()
        aggregated_scores[nid] = float(score)

    return aggregated_scores


def delta_for_triplet(
    node_x: TreeNodeExtraData,
    node_y: TreeNodeExtraData,
    node_z: TreeNodeExtraData,
) -> float:
    """
    ΔD for a single triplet (reference x, parent y, child z):

    ΔD = 2 (x - y)·(z - y) / p

    y ─── z
     ⋱  ⋰
       x
    """
    x = np.asarray(node_x.tree_node.ltqsAIRoot, dtype=float)
    y = np.asarray(node_y.tree_node.ltqsAIRoot, dtype=float)
    z = np.asarray(node_z.tree_node.ltqsAIRoot, dtype=float)
    return 2.0 * float(np.dot(x - y, z - y)) / len(x)


def accumulate_delta_deviation_scores_along_lineage(
    node_data_lookup: dict[str, TreeNodeExtraData],
    source_node_id: str,
    reference_node_id: str,
    n_steps: int = 0,
    direction: Literal["up", "down"] = "up",
    target_node_id: str | None = None,
    smoothed: bool | None = False,
) -> tuple[float, str]:
    """
    Walk a lineage starting at source_node_id and accumulate signed ΔD scores, all taken
    against a single fixed reference node reference_node_id.

    Every step reads ΔD[branch, reference_node_id] (the same reference column),
    so by telescoping the accumulated value equals
        D(reference, end) - D(reference, source).
    (When reference_node_id == source_node_id this reduces to D(source, end),
    since D(source, source) = 0.)
        - child -> parent (toward root): accumulate -ΔD[branch, reference]
        - parent -> child (toward leaf): accumulate +ΔD[branch, reference]

    Two modes:
        - target_node_id is None: walk n_steps in `direction`.
        - target_node_id given: walk the lineage from source to target;
          n_steps and direction are ignored. (currently no check if lineage exists)

    Requires compute_delta_deviation_from_parent to have been run with
    reference_node_id among the reference nodes (e.g. reference_node_ids=None),
    and normalize_by_branch_length=False (normalized ΔD cannot be accumulated to D).

    Parameters
    ----------
    node_data_lookup : dict[str, TreeNodeExtraData]
        Map from node id to TreeNodeExtraData with delta_deviation_from_parent set.
    source_node_id : str
        Node where the walk starts.
    reference_node_id : str
        Reference node x held fixed for every step; the ΔD column accumulated.
    n_steps : int
        Number of branches to traverse when target_node_id is None.
    direction : {"up", "down"}
        Walk toward the root ("up") or the leaves ("down") when target_node_id
        is None. For "down", branch points follow childNodes[0].
    target_node_id : str | None
        If given, walk the unique lineage from source to this node instead;
        n_steps and direction are ignored.
    smoothed : bool | None
        If given (True), use smoothed delta-deviation values

    Returns
    -------
    accumulated_score : float
        Σ signed ΔD[·, reference] over traversed branches
        == D(reference, end_node_id) - D(reference, source_node_id).
    end_node_id : str
        Node id reached at the end of the walk.
    """
    if smoothed and all(
        nd.delta_deviation_from_parent_smooth is None
        for nd in node_data_lookup.values()
    ):
        smoothed = False
        print("No smoothed values found. Using unsmoothed values")

    if target_node_id is not None:
        # target pins a unique lineage, so n_steps and direction are ignored.
        # TODO: verify source and target lie on the same lineage (one an
        # ancestor of the other); no check for now.

        # Case 1: target is an ancestor of source -> walk up from source.
        node: TreeNode | None = node_data_lookup[source_node_id].tree_node
        upward_lineage_nodes: list[TreeNode] = []
        while node is not None:
            if node.nodeId == target_node_id:
                accumulated_score: float = 0.0
                for c in upward_lineage_nodes:
                    if smoothed:
                        row = node_data_lookup[
                            c.nodeId
                        ].delta_deviation_from_parent_smooth
                    else:
                        row = node_data_lookup[c.nodeId].delta_deviation_from_parent
                    assert row is not None, (
                        f"delta_deviation_from_parent is None for node {c.nodeId}"
                    )
                    accumulated_score -= row[reference_node_id]
                return accumulated_score, target_node_id
            upward_lineage_nodes.append(node)
            node = node.parentNode

        # Case 2: target is a descendant of source -> walk up from target.
        node = node_data_lookup[target_node_id].tree_node
        downward_lineage_nodes: list[TreeNode] = []
        while node is not None and node.nodeId != source_node_id:
            downward_lineage_nodes.append(node)
            node = node.parentNode
        accumulated_score = 0.0
        for c in downward_lineage_nodes:
            if smoothed:
                row = node_data_lookup[c.nodeId].delta_deviation_from_parent_smooth
            else:
                row = node_data_lookup[c.nodeId].delta_deviation_from_parent
            assert row is not None, (
                f"delta_deviation_from_parent is None for node {c.nodeId}"
            )
            accumulated_score += row[reference_node_id]
        return accumulated_score, target_node_id

    current: TreeNode = node_data_lookup[source_node_id].tree_node
    accumulated_score = 0.0
    for _ in range(n_steps):
        if direction == "up":
            parent: TreeNode | None = current.parentNode
            if parent is None:
                raise ValueError(
                    f"reached root at {current.nodeId}; cannot take {n_steps} 'up' steps"
                )
            row = (
                node_data_lookup[current.nodeId].delta_deviation_from_parent_smooth
                if smoothed
                else node_data_lookup[current.nodeId].delta_deviation_from_parent
            )
            assert row is not None
            accumulated_score += -row[reference_node_id]
            current = parent
        else:  # "down"
            # childNodes[0] for now.
            if current.isLeaf or not current.childNodes:
                raise ValueError(
                    f"reached leaf at {current.nodeId}; cannot take {n_steps} 'down' steps"
                )
            child: TreeNode = current.childNodes[0]
            row = (
                node_data_lookup[child.nodeId].delta_deviation_from_parent_smooth
                if smoothed
                else node_data_lookup[child.nodeId].delta_deviation_from_parent
            )
            assert row is not None
            accumulated_score += row[reference_node_id]
            current = child
    return accumulated_score, current.nodeId


def sample_reference_nodes(
    candidate_node_ids: Iterable[str],
    n_references: int,
    seed: int,
) -> list[str]:
    """
    Randomly pick reference nodes from a cell group, e.g. the DE leaves of one Bonsai
    cluster.

    Candidates are sorted before sampling, so the result depends only on the group,
    n_references and seed, not on the order the group is passed in.

    Parameters
    ----------
    candidate_node_ids : Iterable[str]
        Node ids of the cell group to pick from.
    n_references : int
        Number of references to pick, without replacement.
    seed : int
        Seed of the random generator.

    Returns
    -------
    reference_node_ids : list[str]
        Picked node ids, sorted.
    """
    candidates = sorted(set(candidate_node_ids))
    if n_references > len(candidates):
        raise ValueError(
            f"cannot pick {n_references} references from {len(candidates)} candidates"
        )
    picked = np.random.default_rng(seed).choice(
        len(candidates), size=n_references, replace=False
    )
    return [candidates[i] for i in sorted(picked)]


def normalize_convergence(
    tree_distance: np.ndarray,
    direct_distance: np.ndarray,
    denominator: Literal["raw", "d", "T", "median_d", "T_plus_d", "median_T_plus_d"],
) -> np.ndarray:
    """
    Scale D = T - d for the same pairs in two posterior distance arrays.

    T sums posterior distances along the tree path. d is the direct posterior
    squared distance. Pass aligned scipy condensed vectors or symmetric square
    matrices with zero diagonal. Medians use all distinct unordered pairs in
    the input, so normalize before subsetting a heatmap. median_T_plus_d takes
    the median of pairwise sums. Self-pairs and zero divisors return NaN.
    """
    tree = np.asarray(tree_distance, dtype=np.float64)
    direct = np.asarray(direct_distance, dtype=np.float64)
    if tree.shape != direct.shape or tree.ndim not in (1, 2) or not tree.size:
        raise ValueError("expected matching nonempty pair vectors or distance matrices")
    if tree.ndim == 2:
        values = normalize_convergence(
            squareform(tree), squareform(direct), denominator
        )
        matrix = squareform(values)
        np.fill_diagonal(matrix, np.nan)
        return matrix

    for distance in (tree, direct):
        if not np.isfinite(distance).all():
            raise ValueError("distances must be finite")
        if distance.min() < -16 * np.finfo(np.float64).eps * max(1.0, distance.max()):
            raise ValueError("distances must be nonnegative")
    # Exact zero-length paths can yield small signed errors in the covariance term.
    if tree.min() < 0:
        tree = tree.clip(min=0)
    if direct.min() < 0:
        direct = direct.clip(min=0)
    score = tree - direct
    if denominator == "raw":
        return score
    if denominator == "T":
        scale = tree
    elif denominator in ("d", "median_d"):
        scale = direct
    elif denominator in ("T_plus_d", "median_T_plus_d"):
        scale = tree + direct
    else:
        raise ValueError(f"unknown convergence denominator {denominator!r}")
    if denominator in ("median_d", "median_T_plus_d"):
        median = np.median(scale)
        if median == 0:
            return np.full_like(score, np.nan)
        score /= median
    else:
        valid = scale > 0
        np.divide(score, scale, out=score, where=valid)
        score[~valid] = np.nan
    return score


def compute_mean_deviation_to_references(
    node_data_lookup: dict[str, TreeNodeExtraData],
    reference_node_ids: list[str],
    bonsai_output_folder,
) -> dict[str, float]:
    """
    Deviation score D of every node (internal nodes included), averaged over reference
    nodes.

    For a reference x and a node v (definitions as in compute_delta_deviation_from_parent):
        D(x, v) = tree_d(x, v) - d(x, v)
    D is computed for every reference and the mean over the references is taken per
    node. With a single reference the result is the deviation score towards that
    reference.

    The stored ΔD is not used: on the branches between the root and a reference it is
    not D_{xz} - D_{xy} (see compute_delta_deviation_from_parent), so it cannot be
    accumulated to D there.

    The matching score per branch is
    aggregate_delta_deviation_from_parent(method="mean", target_node_ids=reference_node_ids,
    mask_irelevent_reference_nodes=True).

    Parameters
    ----------
    node_data_lookup : dict[str, TreeNodeExtraData]
        Map from node id to TreeNodeExtraData. Each tree_node must expose
        nodeId, parentNode, childNodes.
    reference_node_ids : list[str]
        Reference nodes to average over, e.g. from sample_reference_nodes.
    bonsai_output_folder
        Final Bonsai output folder (Python or C++ Bonsai), read by pybonsai.

    Returns
    -------
    mean_deviation : dict[str, float]
        A map from node id to the mean of D(x, node) over the references x, for every
        node of the tree.
    """
    if not reference_node_ids:
        raise ValueError("reference_node_ids is empty")
    output = _load_bonsai_output(bonsai_output_folder)
    # d(y, z) of every branch, keyed by the child node z
    branch_d = {
        nid: float(output.posterior_distance(nd.tree_node.parentNode.nodeId, nid))
        for nid, nd in node_data_lookup.items()
        if nd.tree_node.parentNode is not None
    }

    deviation_sum = dict.fromkeys(node_data_lookup, 0.0)
    for ref_id in reference_node_ids:
        # tree_d(x, node): walk the tree outwards from the reference
        tree_d = {ref_id: 0.0}
        stack = [node_data_lookup[ref_id].tree_node]
        while stack:
            node = stack.pop()
            neighbors = [(child, branch_d[child.nodeId]) for child in node.childNodes]
            if node.parentNode is not None:
                neighbors.append((node.parentNode, branch_d[node.nodeId]))
            for neighbor, d in neighbors:
                if neighbor.nodeId not in tree_d:
                    tree_d[neighbor.nodeId] = tree_d[node.nodeId] + d
                    stack.append(neighbor)
        for nid in node_data_lookup:
            deviation_sum[nid] += tree_d[nid] - float(
                output.posterior_distance(ref_id, nid)
            )

    n_references = len(reference_node_ids)
    return {nid: total / n_references for nid, total in deviation_sum.items()}


def _gene_columns(output: BonsaiOutput) -> pd.Index:
    genes = pd.Index(output.feature_ids, name="gene")
    if not genes.is_unique or len(genes) != output.n_features:
        raise ValueError("expected a unique feature ID for every Bonsai feature")
    return genes


GeneWeights = Mapping[str, float] | pd.Series | Iterable[float]
GeneSets = Mapping[str, Iterable[str] | Mapping[str, float] | pd.Series]


def compute_gene_convergence(
    output: BonsaiOutput,
    reference_node_id: str,
    *,
    node_ids: Iterable[str] | None = None,
    genes: Iterable[str] | None = None,
    weights: GeneWeights | None = None,
    gene_sets: GeneSets | None = None,
    aggregate: Literal["mean", "contribution"] | None = None,
    batch_size: int = 1024,
) -> pd.DataFrame:
    """
    Dg against one reference for selected nodes, defaulting to every node.

    The selection and weighting options match compute_pairwise_gene_convergence. For a
    single pair, output.convergence_by_feature(a, b) returns one vector.
    """
    ids = pd.Index(
        output.node_ids if node_ids is None else list(node_ids), name="node_id"
    )
    columns, indices, coeff = _gene_selection(
        output, genes, weights, gene_sets, aggregate
    )
    pairs = ((reference_node_id, n) for n in ids)
    values = _collect_gene_pairs(
        output, pairs, indices, coeff, batch_size, len(ids), len(columns)
    )
    return pd.DataFrame(values, index=ids, columns=columns)


@dataclass
class GenePairScores:
    """Strict upper triangle in scipy condensed order, one column per gene or set."""

    values: np.ndarray
    node_ids: list[str]
    columns: list[str]


def _pair_nodes(output, node_ids):
    ids = (
        [n for n, leaf in zip(output.node_ids, output.is_sample) if leaf]
        if node_ids is None
        else list(node_ids)
    )
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError("select at least two unique node IDs")
    missing = set(ids).difference(output.node_ids)
    if missing:
        raise KeyError(f"unknown node ID {next(iter(missing))!r}")
    return ids


def _gene_selection(output, genes, weights, gene_sets, aggregate):
    """Resolve IDs and weights once, before building the selected posterior cache."""
    features = _gene_columns(output)
    if gene_sets is not None:
        if genes is not None or weights is not None or not gene_sets:
            raise ValueError(
                "supply either named gene_sets or a single genes/weights selection"
            )
        columns = {}
        for name, members in gene_sets.items():
            if isinstance(members, (Mapping, pd.Series)):
                ids = members.keys()
                w = members
            else:
                ids, w = members, None
            columns[name] = _gene_coefficients(features, ids, w, aggregate or "mean")
        coefficients = pd.DataFrame(columns).fillna(0.0)
    elif aggregate is not None or weights is not None:
        mode = aggregate or "mean"
        coefficients = _gene_coefficients(features, genes, weights, mode).to_frame(mode)
    else:
        selected = _gene_coefficients(features, genes, None, "mean").index
        indices = (
            None
            if selected.equals(features)
            else features.get_indexer(selected).tolist()
        )
        return selected, indices, None
    selected = coefficients.index
    indices = (
        None if selected.equals(features) else features.get_indexer(selected).tolist()
    )
    return coefficients.columns, indices, coefficients.to_numpy(dtype=np.float64)


def iter_gene_convergence_pairs(
    output: BonsaiOutput,
    node_ids: Iterable[str] | None = None,
    *,
    genes: Iterable[str] | None = None,
    weights: GeneWeights | None = None,
    gene_sets: GeneSets | None = None,
    aggregate: Literal["mean", "contribution"] | None = None,
    batch_size: int = 1024,
) -> Iterator[pd.DataFrame]:
    """
    Stream the strict upper triangle in scipy condensed pair order.

    Rows are (first, second) pairs. Columns are the requested genes or aggregated sets.
    Default to all leaves. Pass output.node_ids to include internal nodes. See
    compute_pairwise_gene_convergence for the selection and weighting options.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    ids = _pair_nodes(output, node_ids)
    columns, indices, coeff = _gene_selection(
        output, genes, weights, gene_sets, aggregate
    )
    blocks = batched(combinations(ids, 2), batch_size)
    for pairs, values in output._gene_pair_blocks(blocks, indices):
        index = pd.MultiIndex.from_tuples(pairs, names=["first", "second"])
        if coeff is not None:
            values = values @ coeff
        yield pd.DataFrame(values, index=index, columns=columns)


def compute_pairwise_gene_convergence(
    output: BonsaiOutput,
    node_ids: Iterable[str] | None = None,
    *,
    genes: Iterable[str] | None = None,
    weights: GeneWeights | None = None,
    gene_sets: GeneSets | None = None,
    aggregate: Literal["mean", "contribution"] | None = None,
    batch_size: int = 1024,
) -> GenePairScores:
    """
    Return condensed Dg for selected genes or aggregate each batch before storing it.

    Without aggregation, return one column per gene in request order. Omit genes for all
    features. Pass aggregate="mean" or "contribution" to reduce to one column. Weights
    alone imply a weighted mean. For several modules supply gene_sets={name:
    gene_ids_or_gene_to_weight_mapping}, defaulting to means. Contributions divide by
    the full fitted feature count. See aggregate_gene_scores.

    Result values have shape (n*(n-1)//2, n_columns) in node_ids order. Use
    squareform(result.values[:, j]) to expand only column j for display. Use
    iter_gene_convergence_pairs instead if the final result won't fit in RAM.
    """
    ids = _pair_nodes(output, node_ids)
    columns, indices, coeff = _gene_selection(
        output, genes, weights, gene_sets, aggregate
    )
    count = len(ids) * (len(ids) - 1) // 2
    values = _collect_gene_pairs(
        output, combinations(ids, 2), indices, coeff, batch_size, count, len(columns)
    )
    return GenePairScores(values, ids, columns.tolist())


def _collect_gene_pairs(output, pairs, indices, coeff, batch_size, count, width):
    blocks = batched(pairs, batch_size)
    result = np.empty((count, width), dtype=np.float64)
    offset = 0
    for _, values in output._gene_pair_blocks(blocks, indices):
        end = offset + len(values)
        if coeff is None:
            result[offset:end] = values
        else:
            np.matmul(values, coeff, out=result[offset:end])
        offset = end
    return result


def compute_gene_delta_convergence(
    node_data_lookup: Mapping[str, TreeNodeExtraData],
    output: BonsaiOutput,
    reference_node_id: str,
    *,
    branch_ids: Iterable[str] | None = None,
    normalize_by_branch_length: bool = False,
    mask_irrelevant_reference_nodes: bool = True,
) -> pd.DataFrame:
    """
    ΔDg towards x for directed branches y → z, indexed by child ID z.

    Evaluate d_g(y,z) + d_g(x,y) - d_g(x,z) directly, without computing Dg.
    The root has no incoming branch. By default mask branches on the path to
    x and below x, as in compute_delta_deviation_from_parent with masking
    enabled. On the path to x the unmasked formula differs from Dg(z) - Dg(y).
    """
    genes = _gene_columns(output)
    ids = list(node_data_lookup) if branch_ids is None else list(branch_ids)
    if not pd.Index(ids).is_unique:
        raise ValueError("branch IDs must be unique")
    mask = (
        _irrelevant_reference_mask(node_data_lookup, ids, [reference_node_id])[:, 0]
        if mask_irrelevant_reference_nodes
        else np.zeros(len(ids), dtype=bool)
    )
    delta = np.full((len(ids), len(genes)), np.nan, dtype=np.float64)
    distance = output.posterior_distance_by_feature
    direct = {}
    for i, z in enumerate(ids):
        child = node_data_lookup[z].tree_node
        if child.parentNode is None or mask[i]:
            continue
        y = child.parentNode.nodeId
        for n in (y, z):
            if n not in direct:
                direct[n] = distance(reference_node_id, n)
        delta[i] = distance(y, z) + direct[y] - direct[z]
        if normalize_by_branch_length:
            length = float(child.tParent)
            if length == 0:
                delta[i] = np.nan
            else:
                delta[i] /= length
    return pd.DataFrame(delta, index=pd.Index(ids, name="node_id"), columns=genes)


def aggregate_gene_scores(
    scores: pd.DataFrame,
    genes: Iterable[str] | None = None,
    weights: Mapping[str, float] | pd.Series | Iterable[float] | None = None,
    *,
    mode: Literal["mean", "contribution"] = "mean",
) -> pd.Series:
    """
    Aggregate Dg or ΔDg across genes for each node or branch.

    Omit genes for all features (soft) or pass a subset of feature IDs (hard). Both
    accept optional nonnegative weights. A mapping or Series is aligned by gene ID and
    must cover every selected gene. A vector follows the selection order, or the
    original column order when genes is omitted.

    "mean" divides the weighted sum by the selected weight total. With neither genes nor
    weights this recovers the original D or ΔD. "contribution" divides by the full
    number of fitted genes. Pass the full table and select via genes. Contributions sum
    to the original score for a disjoint unweighted partition or when weights across
    sets sum to one per gene. No renormalization across modules is applied. Masked rows
    stay NaN.
    """
    coeff = _gene_coefficients(scores.columns, genes, weights, mode)
    table = scores if genes is None else scores.loc[:, coeff.index]
    return table @ coeff.to_numpy()


def _gene_coefficients(features, genes, weights, mode) -> pd.Series:
    if len(features) == 0 or not features.is_unique:
        raise ValueError("scores need unique, nonempty gene columns")
    if isinstance(genes, str):
        raise TypeError("supply a collection of feature IDs, not a string")
    selected = features if genes is None else pd.Index(list(genes))
    if selected.empty or not selected.is_unique:
        raise ValueError("select at least one gene without duplicates")
    missing = selected.difference(features)
    if len(missing):
        raise KeyError(f"unknown gene {missing[0]!r}")
    if weights is None:
        w = np.ones(len(selected), dtype=np.float64)
    elif isinstance(weights, (Mapping, pd.Series)):
        named = pd.Series(weights, dtype=np.float64)
        if not named.index.is_unique:
            raise ValueError("weight IDs must be unique")
        unknown = named.index.difference(features)
        if len(unknown):
            raise KeyError(f"unknown weight ID {unknown[0]!r}")
        missing = selected.difference(named.index)
        if len(missing):
            raise ValueError(f"missing weight for {missing[0]!r}")
        w = named.loc[selected].to_numpy(dtype=np.float64)
    else:
        if isinstance(genes, (set, frozenset)):
            raise ValueError("use named weights for an unordered gene set")
        w = np.asarray(list(weights), dtype=np.float64)
        if w.shape != (len(selected),):
            raise ValueError("expected one weight per selected gene")
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("weights must be finite and nonnegative")
    if mode == "mean":
        denominator = w.sum()
        if denominator == 0:
            raise ValueError("weighted mean requires positive total weight")
    elif mode == "contribution":
        denominator = len(features)
    else:
        raise ValueError(f"unknown aggregation mode {mode!r}")
    return pd.Series(w / denominator, index=selected)


@dataclass
class ConvergingSubtree:
    """
    Result of find_converging_subtree.

    Attributes
    ----------
    root_id : str
        Node id of the subtree root.
    node_ids : set[str]
        Subtree root and all its descendants (internal nodes and leaves).
    average_score : float
        Mean score over node_ids.
    n_candidates : int
        Number of subtrees meeting the requested threshold in the search region.
    """

    root_id: str
    node_ids: set[str]
    average_score: float
    n_candidates: int


def find_converging_subtree(
    node_data_lookup: Mapping[str, TreeNodeExtraData],
    scores: Mapping[str, float],
    threshold: float,
    within_node_id: str | None = None,
    *,
    direction: Literal["above", "below"] = "above",
) -> ConvergingSubtree:
    """
    Largest complete subtree whose mean score is strictly above or below threshold.

    Count each node once, including internal nodes. Ties in size go to the first
    node visited in the top-down traversal. Independent searches may overlap.

    Parameters
    ----------
    node_data_lookup : Mapping[str, TreeNodeExtraData]
        Map from node id to TreeNodeExtraData; only tree_node (nodeId, childNodes,
        parentNode) is read.
    scores : Mapping[str, float]
        Score of every node, e.g. the deviation score towards a reference. Must cover
        every node of the tree (or of the clade below within_node_id).
    threshold : float
        Cutoff for the mean over the subtree.
    within_node_id : str | None
        If given, search only the clade below this node (itself included), e.g. a
        clade found at a lower threshold.
    direction : {"above", "below"}
        Use "below" to select a low-scoring subtree in the same clade.

    Returns
    -------
    ConvergingSubtree
    """
    if direction not in ("above", "below"):
        raise ValueError("direction must be 'above' or 'below'")
    if within_node_id is None:
        start = next(
            nd.tree_node
            for nd in node_data_lookup.values()
            if nd.tree_node.parentNode is None
        )
    else:
        start = node_data_lookup[within_node_id].tree_node

    # nodes from the search root down, so the reversed list has every child before its parent
    nodes_top_down: list[TreeNode] = []
    stack = [start]
    while stack:
        node = stack.pop()
        nodes_top_down.append(node)
        stack.extend(node.childNodes)

    # Compute each mean once so a returned mean used as a cutoff is excluded.
    subtree_size: dict[str, int] = {}
    subtree_sum: dict[str, float] = {}
    for node in reversed(nodes_top_down):
        subtree_size[node.nodeId] = 1 + sum(
            subtree_size[child.nodeId] for child in node.childNodes
        )
        subtree_sum[node.nodeId] = float(scores[node.nodeId]) + sum(
            subtree_sum[child.nodeId] for child in node.childNodes
        )

    qualifies = gt if direction == "above" else lt
    candidates = []
    for node in nodes_top_down:
        mean = subtree_sum[node.nodeId] / subtree_size[node.nodeId]
        if qualifies(mean, threshold):
            candidates.append(node.nodeId)
    if not candidates:
        raise ValueError(
            f"no subtree has a mean score {direction} {threshold}"
            + (f" within {within_node_id}" if within_node_id is not None else "")
        )
    root_id = max(candidates, key=lambda nid: subtree_size[nid])

    node_ids: set[str] = set()
    stack = [node_data_lookup[root_id].tree_node]
    while stack:
        node = stack.pop()
        node_ids.add(node.nodeId)
        stack.extend(node.childNodes)

    return ConvergingSubtree(
        root_id=root_id,
        node_ids=node_ids,
        average_score=subtree_sum[root_id] / subtree_size[root_id],
        n_candidates=len(candidates),
    )


def backtrack_lineage(
    node_data_lookup: Mapping[str, TreeNodeExtraData],
    node_id: str,
    *,
    ancestor_id: str | None = None,
) -> tuple[list[str], np.ndarray]:
    """
    Return ordered node IDs and cumulative Bonsai t from ancestor to endpoint.

    Include both ends. The ancestor defaults to the tree root. Distances start at zero
    even when the path starts inside a clade.
    """
    node = node_data_lookup[node_id].tree_node
    ids = [node.nodeId]
    lengths = []
    while node.nodeId != ancestor_id and node.parentNode is not None:
        lengths.append(float(node.tParent))
        node = node.parentNode
        ids.append(node.nodeId)
    if ancestor_id is not None and node.nodeId != ancestor_id:
        raise ValueError(f"{ancestor_id!r} is not an ancestor of {node_id!r}")
    return ids[::-1], np.cumsum([0.0, *reversed(lengths)], dtype=np.float64)


def project_tree_to_embedding(
    node_data_lookup: Mapping[str, TreeNodeExtraData],
    embedding: pd.DataFrame,
    posterior_distance: Callable[[str, str], float],
    *,
    node_ids: Iterable[str] | None = None,
    k: int = 15,
) -> pd.DataFrame:
    """
    Project Bonsai nodes onto two embedding columns indexed by cell ID.

    Pass `out.posterior_distance` from pybonsai. CellState leaves use the centroid of
    their cell_ids from compute_tree_node_level_and_label. Internal nodes use the k
    nearest leaves weighted by exp(-d / d_k), as in
    slides/scripts/diffmap_trajectory_fig.py. Distances are already squared. node_ids
    limits the output, while all leaves remain available as neighbors.
    """
    if k < 1:
        raise ValueError("k must be positive")
    if embedding.shape[1] != 2 or not embedding.index.is_unique:
        raise ValueError("embedding needs two columns and unique cell IDs")
    leaves = [n for n, nd in node_data_lookup.items() if nd.tree_node.isLeaf]
    if not leaves:
        raise ValueError("tree has no leaves")
    cells = [node_data_lookup[n].cell_ids or (n,) for n in leaves]
    xy = embedding.loc[[c for group in cells for c in group]].to_numpy(dtype=np.float64)
    if not np.isfinite(xy).all():
        raise ValueError("cell coordinates must be finite")
    sizes = np.array([len(group) for group in cells], dtype=np.int64)
    starts = sizes.cumsum() - sizes
    leaf_xy = np.add.reduceat(xy, starts, axis=0) / sizes[:, None]
    leaf_index = {n: i for i, n in enumerate(leaves)}
    ids = list(node_data_lookup) if node_ids is None else list(dict.fromkeys(node_ids))
    coords = np.empty((len(ids), 2), dtype=np.float64)
    for i, n in enumerate(ids):
        if n not in node_data_lookup:
            raise KeyError(n)
        if n in leaf_index:
            coords[i] = leaf_xy[leaf_index[n]]
            continue
        # Stream one row at a time even for a full tree overlay.
        d = np.fromiter(
            (posterior_distance(n, leaf) for leaf in leaves), dtype=np.float64
        )
        # Zero-length branches can leave signed roundoff in posterior distances.
        tol = 16 * np.finfo(np.float64).eps * max(1.0, d.max())
        if not np.isfinite(d).all() or np.any(d < -tol):
            raise ValueError(f"invalid posterior distance for {n!r}")
        d[d <= tol] = 0.0
        nearest = np.argsort(d)[:k]
        scale = d[nearest[-1]]
        if scale == 0:
            # Include all coincident leaves so tree traversal order cannot break ties.
            coords[i] = leaf_xy[d == 0].mean(axis=0)
        else:
            weights = np.exp(-d[nearest] / scale)
            coords[i] = np.average(leaf_xy[nearest], axis=0, weights=weights)
    return pd.DataFrame(coords, index=ids, columns=embedding.columns)


def overlay_tree_on_embedding(
    ax: Axes,
    node_data_lookup: Mapping[str, TreeNodeExtraData],
    node_xy: pd.DataFrame,
    node_ids: Iterable[str] | None = None,
    *,
    color: str = "#0072BD",
    linewidth: float = 1.2,
    node_size: float = 6.0,
    alpha: float = 1.0,
    label: str | None = None,
    zorder: float = 3,
) -> LineCollection:
    """
    Draw a tree, subtree or lineage on an existing embedding axes.

    By default draw all projected nodes. Pass a subtree's node_ids or the IDs from
    backtrack_lineage to draw only edges with both ends selected.
    """
    from matplotlib.collections import LineCollection

    if node_xy.shape[1] != 2 or not node_xy.index.is_unique:
        raise ValueError("node_xy needs two columns and unique node IDs")
    ids = list(node_xy.index) if node_ids is None else list(dict.fromkeys(node_ids))
    coords = node_xy.loc[ids].to_numpy(dtype=np.float64)
    index = {n: i for i, n in enumerate(ids)}
    segments = []
    for i, n in enumerate(ids):
        parent = node_data_lookup[n].tree_node.parentNode
        if parent is not None and parent.nodeId in index:
            segments.append([coords[index[parent.nodeId]], coords[i]])
    lines = LineCollection(
        segments,
        colors=color,
        linewidths=linewidth,
        alpha=alpha,
        label=label,
        zorder=zorder,
        capstyle="round",
    )
    ax.add_collection(lines)
    if node_size:
        ax.scatter(
            *coords.T, s=node_size, color=color, alpha=alpha, lw=0, zorder=zorder
        )
    return lines


def write_scout_annotation(
    columns: Mapping[str, Mapping[str, Any]], path: str | Path
) -> pd.DataFrame:
    """
    Write per-node values as a Bonsai-scout annotation table.

    Bonsai-scout (``scripts/run_bonsai_web.sh``, ``--annotations``) matches the first
    column against every node id of the tree, so internal nodes take values as well as
    leaves. Every entry of ``columns`` becomes one colouring: numbers get a continuous
    colour map, strings (e.g. ``"cluster 3"``) a categorical one. A node a column does
    not cover is left blank, which the viewer reads as missing.

    Parameters
    ----------
    columns : Mapping[str, Mapping[str, Any]]
        Column name to {node id: value}.
    path : str | Path
        Output file; ``.tsv`` is tab separated, anything else comma separated.

    Returns
    -------
    pd.DataFrame
        The written table, indexed by node id.
    """
    frame = pd.DataFrame(
        {name: pd.Series(dict(values)) for name, values in columns.items()}
    )
    # the viewer drops a column without values, so fail here instead
    empty = [name for name in frame.columns if frame[name].isna().all()]
    if empty:
        raise ValueError(f"columns without values: {empty}")
    frame.index.name = "node_id"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep="\t" if path.suffix == ".tsv" else ",")
    return frame
