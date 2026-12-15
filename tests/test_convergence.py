"""By-level distances in bonsai_loop.convergence on the Bonsai output vendored in penjing."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pybonsai import BonsaiOutput

from bonsai_loop.bonsai_lib import (
    Layout_Tree,
    get_pdists_on_tree_euclidean,
    get_pdists_posterior,
    read_newick,
)
from bonsai_loop.convergence import (
    accumulate_delta_deviation_scores_along_lineage,
    aggregate_gene_scores,
    compute_gene_convergence,
    compute_gene_delta_convergence,
    compute_pairwise_gene_convergence,
    iter_gene_convergence_pairs,
    compute_mean_deviation_to_references,
    backtrack_lineage,
    overlay_tree_on_embedding,
    project_tree_to_embedding,
    compute_delta_deviation_from_parent,
    compute_tree_node_level_and_label,
    find_converging_subtree,
    get_pdists_embedding_by_level,
    get_pdists_on_tree_by_level,
    normalize_convergence,
)

PENJING_TREE = (
    Path(__file__).resolve().parents[1]
    / "packages/pybonsai/third_party/penjing/tests/data/bonsai_output/final_bonsai_tree"
)


@pytest.fixture
def tree_and_lookup():
    """Stand-ins with the two things the by-level functions read: edges and levels."""
    if not PENJING_TREE.is_dir():
        pytest.skip(f"{PENJING_TREE} missing; run `git submodule update --init`")
    output = BonsaiOutput(PENJING_TREE)
    id_of_index = dict(zip(output.node_index.tolist(), output.node_ids))
    edges = pd.DataFrame(
        [
            (id_of_index[int(parent)], node_id, length)
            for node_id, parent, length in zip(
                output.node_ids, output.parent_index, output.branch_length
            )
            if parent != -1
        ],
        columns=["source", "target", "dist"],
    )
    tree = SimpleNamespace(get_edge_dataframe=lambda: edges)
    # leaves at level 0, every other node at level 1
    node_data_lookup = {
        node_id: SimpleNamespace(topological_level=0 if is_sample else 1)
        for node_id, is_sample in zip(output.node_ids, output.is_sample)
    }
    return tree, node_data_lookup


def test_tree_distances_by_level(tree_and_lookup):
    tree, node_data_lookup = tree_and_lookup
    dists_t, node_ids = get_pdists_on_tree_by_level(tree, node_data_lookup, "bonsai_t")
    dists_e, node_ids_e = get_pdists_on_tree_by_level(
        tree, node_data_lookup, "euclidean", bonsai_output_folder=PENJING_TREE
    )
    assert node_ids == node_ids_e
    assert all(node_data_lookup[node_id].topological_level == 0 for node_id in node_ids)
    np.testing.assert_allclose(
        dists_e,
        get_pdists_on_tree_euclidean(PENJING_TREE / "tree.nwk", PENJING_TREE, node_ids),
        rtol=1e-7,
    )
    # each branch's posterior distance is its fitted branch length
    np.testing.assert_allclose(dists_e, dists_t, rtol=1e-3)

    with pytest.raises(ValueError, match="bonsai_output_folder"):
        get_pdists_on_tree_by_level(tree, node_data_lookup, "euclidean")


def test_embedding_distances_by_level(tree_and_lookup):
    _, node_data_lookup = tree_and_lookup
    dists, node_ids = get_pdists_embedding_by_level(
        node_data_lookup, PENJING_TREE, level=1
    )
    assert all(node_data_lookup[node_id].topological_level == 1 for node_id in node_ids)
    np.testing.assert_array_equal(dists, get_pdists_posterior(PENJING_TREE, node_ids))


@pytest.fixture
def rerooted_tree_and_lookup():
    """The vendored tree as Layout_Tree nodes, rerooted at the node above its first leaf."""
    if not PENJING_TREE.is_dir():
        pytest.skip(f"{PENJING_TREE} missing; run `git submodule update --init`")
    output = BonsaiOutput(PENJING_TREE)
    node_index = {node_id: i for i, node_id in enumerate(output.node_ids)}
    tree = Layout_Tree()
    tree.from_newick(
        read_newick(PENJING_TREE / "tree.nwk"), node_id_to_vert_ind=node_index
    )
    tree.root.storeParent()
    first_leaf = output.node_ids[int(np.flatnonzero(output.is_sample)[0])]
    new_root = tree.get_vert_ind_to_node_DF()[node_index[first_leaf]].parentNode
    tree.reset_root(new_root.vert_ind)
    node_data_lookup = compute_tree_node_level_and_label(tree, "topological")
    return tree, node_data_lookup


def deviation(first: str, second: str) -> float:
    """D of two nodes: posterior distance along the tree path minus the direct one."""
    if first == second:
        return 0.0
    nodes = [first, second]
    tree_d = get_pdists_on_tree_euclidean(
        PENJING_TREE / "tree.nwk", PENJING_TREE, nodes
    )
    return float(tree_d[0] - get_pdists_posterior(PENJING_TREE, nodes)[0])


def test_delta_deviation_is_the_change_of_deviation_along_a_branch(
    rerooted_tree_and_lookup,
):
    tree, node_data_lookup = rerooted_tree_and_lookup
    leaves = [nid for nid, nd in node_data_lookup.items() if nd.tree_node.isLeaf]
    references = [leaves[5], leaves[40]]
    compute_delta_deviation_from_parent(
        node_data_lookup,
        reference_node_ids=references,
        normalize_by_branch_length=False,
        bonsai_output_folder=PENJING_TREE,
    )
    # every node but the root has a branch to its parent
    rows = {
        nid: nd.delta_deviation_from_parent
        for nid, nd in node_data_lookup.items()
        if nd.delta_deviation_from_parent is not None
    }
    assert set(node_data_lookup) - set(rows) == {tree.root.nodeId}

    def below(node) -> set[str]:
        found, stack = set(), [node]
        while stack:
            current = stack.pop()
            found.add(current.nodeId)
            stack.extend(current.childNodes)
        return found

    checked = 0
    for child_id in leaves[:6] + [nid for nid in rows if nid not in leaves][:6]:
        child = node_data_lookup[child_id].tree_node
        for reference in references:
            # the identity holds for references outside the subtree of the child
            if reference in below(child):
                continue
            expected = deviation(reference, child_id) - deviation(
                reference, child.parentNode.nodeId
            )
            assert rows[child_id][reference] == pytest.approx(expected, abs=1e-9)
            checked += 1
    assert checked >= 10

    with pytest.raises(ValueError, match="bonsai_output_folder"):
        compute_delta_deviation_from_parent(node_data_lookup, references)


def test_accumulated_delta_deviation_recovers_the_deviation(rerooted_tree_and_lookup):
    tree, node_data_lookup = rerooted_tree_and_lookup
    # a leaf and a reference under different children of the root
    first, second = tree.root.childNodes[0], tree.root.childNodes[-1]

    def first_leaf_below(node) -> str:
        while not node.isLeaf:
            node = node.childNodes[0]
        return node.nodeId

    leaf, reference = first_leaf_below(first), first_leaf_below(second)
    compute_delta_deviation_from_parent(
        node_data_lookup,
        reference_node_ids=[reference],
        normalize_by_branch_length=False,
        bonsai_output_folder=PENJING_TREE,
    )
    n_steps, node = 0, node_data_lookup[leaf].tree_node
    while node.parentNode is not None:
        n_steps, node = n_steps + 1, node.parentNode
    accumulated, end_node_id = accumulate_delta_deviation_scores_along_lineage(
        node_data_lookup, leaf, reference, n_steps=n_steps, direction="up"
    )
    assert end_node_id == tree.root.nodeId
    assert accumulated == pytest.approx(
        deviation(reference, end_node_id) - deviation(reference, leaf), abs=1e-9
    )
    # one more step would leave the tree
    with pytest.raises(ValueError, match="reached root"):
        accumulate_delta_deviation_scores_along_lineage(
            node_data_lookup, leaf, reference, n_steps=n_steps + 1, direction="up"
        )


def test_find_converging_subtree_on_a_toy_tree():
    """root -> (A, C); A -> (a1, a2); C -> (c1, D); D -> (d1, d2)."""
    edges = {"root": ["A", "C"], "A": ["a1", "a2"], "C": ["c1", "D"], "D": ["d1", "d2"]}
    nodes = {
        nid: SimpleNamespace(nodeId=nid, childNodes=[], parentNode=None)
        for nid in ["root", "A", "a1", "a2", "C", "c1", "D", "d1", "d2"]
    }
    for parent, children in edges.items():
        for child in children:
            nodes[parent].childNodes.append(nodes[child])
            nodes[child].parentNode = nodes[parent]
    lookup = {nid: SimpleNamespace(tree_node=node) for nid, node in nodes.items()}
    scores = {
        "root": 0,
        "A": 0,
        "a1": 0,
        "a2": 3,
        "C": 1,
        "c1": 1,
        "D": 2,
        "d1": 2,
        "d2": 2,
    }

    # C subtree: mean 8/5 = 1.6; D subtree: 2; whole tree: 11/9; A subtree: 1
    result = find_converging_subtree(lookup, scores, threshold=1.5)
    assert result.root_id == "C"
    assert result.node_ids == {"C", "c1", "D", "d1", "d2"}
    assert result.average_score == pytest.approx(1.6)
    assert result.n_candidates == 5  # C, D, d1, d2, a2

    # above the C mean only D (and single nodes) remain
    assert find_converging_subtree(lookup, scores, threshold=1.7).root_id == "D"
    # below the overall mean the whole tree qualifies
    assert find_converging_subtree(lookup, scores, threshold=1.0).root_id == "root"
    # restricted search stays inside the clade
    assert (
        find_converging_subtree(lookup, scores, 0.5, within_node_id="A").root_id == "A"
    )
    with pytest.raises(ValueError):
        find_converging_subtree(lookup, scores, threshold=5.0)

    high = find_converging_subtree(lookup, scores, 1.7, within_node_id="C")
    low = find_converging_subtree(
        lookup, scores, 1.7, within_node_id="C", direction="below"
    )
    assert low.root_id == "C" and high.node_ids < low.node_ids
    assert low.average_score == 1.6 and low.n_candidates == 2
    assert (
        find_converging_subtree(
            lookup, scores, low.average_score, "C", direction="below"
        ).root_id
        == "c1"
    )
    with pytest.raises(ValueError, match="below"):
        find_converging_subtree(lookup, scores, 1, "C", direction="below")
    with pytest.raises(ValueError, match="direction"):
        find_converging_subtree(lookup, scores, 1, direction="other")


@pytest.fixture
def mixed_tree():
    def node(name, length, *children):
        parent = SimpleNamespace(
            nodeId=name,
            tParent=length,
            childNodes=children,
            parentNode=None,
            isLeaf=not children,
        )
        for child in children:
            child.parentNode = parent
        return parent

    return SimpleNamespace(
        root=node(
            "root",
            None,
            node("clade", 2, node("group", 0.5), node("single", 1)),
            node("state", 3),
        )
    )


@pytest.mark.parametrize("self_map", [False, True])
def test_mixed_membership_and_paths(mixed_tree, self_map):
    mapping = {"a": "group", "b": "group", "c": "group", "d": "state", "e": "group"}
    if self_map:
        mapping["single"] = "single"
    labels = pd.Series(
        {"a": "PGC", "b": "PGC", "c": "DE", "d": "PGC", "single": "DE", "e": pd.NA}
    )
    lookup = compute_tree_node_level_and_label(
        mixed_tree, "topological", cell_to_leaf=pd.Series(mapping), cell_labels=labels
    )
    assert lookup["single"].is_cellstate is False
    assert lookup["state"].is_cellstate is True
    assert lookup["group"].is_cellstate is True
    assert lookup["clade"].is_cellstate is None
    assert lookup["group"].identity == pytest.approx({"PGC": 2 / 3, "DE": 1 / 3})
    assert lookup["clade"].identity == pytest.approx({"PGC": 0.5, "DE": 0.5})
    assert lookup["root"].identity == pytest.approx({"PGC": 0.6, "DE": 0.4})
    assert set(lookup["root"].cell_ids) == set(labels.index)
    assert lookup["root"].n_leaves == 3 and lookup["root"].n_labeled_cells == 5
    ids, t = backtrack_lineage(lookup, "group")
    assert ids == ["root", "clade", "group"]
    np.testing.assert_allclose(t, [0, 2, 2.5])
    ids, t = backtrack_lineage(lookup, "single", ancestor_id="clade")
    assert ids == ["clade", "single"]
    np.testing.assert_allclose(t, [0, 1])
    assert backtrack_lineage(lookup, "root")[0] == ["root"]
    with pytest.raises(ValueError, match="ancestor"):
        backtrack_lineage(lookup, "group", ancestor_id="single")


def test_membership_errors_and_single_cells(mixed_tree):
    lookup = compute_tree_node_level_and_label(
        mixed_tree, "topological", {"group": "A", "single": "B", "state": "A"}
    )
    assert lookup["group"].is_cellstate is False
    assert lookup["root"].identity == pytest.approx({"A": 2 / 3, "B": 1 / 3})
    with pytest.raises(ValueError, match="also assigned"):
        compute_tree_node_level_and_label(
            mixed_tree, "topological", cell_to_leaf={"single": "group", "d": "state"}
        )
    with pytest.raises(ValueError, match="one leaf"):
        compute_tree_node_level_and_label(
            mixed_tree,
            "topological",
            cell_to_leaf=pd.Series(["group", "state"], index=["x", "x"]),
        )
    with pytest.raises(ValueError, match="missing member"):
        compute_tree_node_level_and_label(mixed_tree, "topological", cell_to_leaf={})


def test_projection_and_overlay(mixed_tree):
    from matplotlib.figure import Figure

    lookup = compute_tree_node_level_and_label(
        mixed_tree,
        "topological",
        cell_to_leaf={"a": "group", "b": "group", "single": "single", "c": "state"},
    )
    embedding = pd.DataFrame(
        [[4, 0], [2, 2], [0, 0], [9, 9]], index=["single", "a", "b", "c"]
    )
    d = {"group": 1.0, "single": 2.0, "state": 3.0}
    xy = project_tree_to_embedding(
        lookup, embedding, lambda n, leaf: d[leaf] if n == "root" else 0.0, k=2
    )
    np.testing.assert_allclose(xy.loc["group"], [1, 1])
    np.testing.assert_allclose(xy.loc["single"], [4, 0])
    np.testing.assert_allclose(xy.loc["clade"], [14 / 3, 10 / 3])
    with pytest.raises(ValueError, match="invalid posterior distance"):
        project_tree_to_embedding(lookup, embedding, lambda n, leaf: -0.1)
    np.testing.assert_allclose(
        xy.loc["root"],
        np.average([[1, 1], [4, 0]], axis=0, weights=np.exp([-0.5, -1.0])),
    )
    assert np.isfinite(xy.to_numpy()).all()
    ax = Figure().subplots()
    assert len(overlay_tree_on_embedding(ax, lookup, xy).get_segments()) == 4
    assert (
        len(
            overlay_tree_on_embedding(
                ax, lookup, xy, {"group", "single", "clade"}
            ).get_segments()
        )
        == 2
    )
    path, _ = backtrack_lineage(lookup, "single")
    partial = project_tree_to_embedding(
        lookup, embedding, lambda n, leaf: d[leaf], node_ids=path
    )
    edges = overlay_tree_on_embedding(ax, lookup, partial).get_segments()
    np.testing.assert_allclose(edges, [partial.loc[path[:2]], partial.loc[path[1:]]])


@pytest.mark.parametrize(
    ("denominator", "scale"),
    [
        ("raw", 1),
        ("d", [5, 8, 2]),
        ("T", [10, 4, 9]),
        ("median_d", 5),
        ("T_plus_d", [15, 12, 11]),
        ("median_T_plus_d", 12),
    ],
)
def test_convergence_normalizations(denominator, scale):
    from scipy.spatial.distance import squareform

    tree = np.array([10, 4, 9], dtype=np.float64)
    direct = np.array([5, 8, 2], dtype=np.float64)
    expected = np.array([5, -4, 7], dtype=np.float64) / scale
    np.testing.assert_allclose(
        normalize_convergence(tree, direct, denominator), expected
    )
    matrix = normalize_convergence(squareform(tree), squareform(direct), denominator)
    assert np.isnan(matrix.diagonal()).all()
    np.testing.assert_allclose(matrix, matrix.T)
    np.testing.assert_allclose(squareform(matrix, checks=False), expected)
    scaled = normalize_convergence(tree * 7, direct * 7, denominator)
    np.testing.assert_allclose(
        scaled, expected * 7 if denominator == "raw" else expected
    )


def test_convergence_zero_distances():
    tree = np.array([0, 0, 2], dtype=np.float64)
    direct = np.array([0, 1, 0], dtype=np.float64)
    np.testing.assert_allclose(
        normalize_convergence(tree, direct, "T"), [np.nan, np.nan, 1]
    )
    np.testing.assert_allclose(
        normalize_convergence(tree, direct, "d"), [np.nan, -1, np.nan]
    )
    np.testing.assert_allclose(
        normalize_convergence(tree, direct, "T_plus_d"), [np.nan, -1, 1]
    )
    assert np.isnan(normalize_convergence(tree, direct, "median_d")).all()
    with pytest.raises(ValueError, match="matching"):
        normalize_convergence(tree[:2], direct, "d")
    with pytest.raises(ValueError, match="nonnegative"):
        normalize_convergence(tree, -direct, "T")
    with pytest.raises(ValueError, match="unknown"):
        normalize_convergence(tree, direct, "not_a_scale")


@pytest.mark.parametrize(
    "normalize,mask", [(False, True), (True, True), (False, False)]
)
def test_gene_convergence_recovers_node_and_branch_scores(
    rerooted_tree_and_lookup, normalize, mask
):
    tree, lookup = rerooted_tree_and_lookup
    out = BonsaiOutput(PENJING_TREE)
    ref = out.node_ids[3]
    dg = compute_gene_convergence(out, ref, node_ids=lookup)
    delta = compute_gene_delta_convergence(
        lookup,
        out,
        ref,
        normalize_by_branch_length=normalize,
        mask_irrelevant_reference_nodes=mask,
    )
    assert dg.columns.tolist() == out.feature_ids
    assert dg.index.tolist() == list(lookup)
    assert delta.loc[tree.root.nodeId].isna().all()
    np.testing.assert_allclose(dg.loc[ref], 0, atol=1e-12)
    d = compute_mean_deviation_to_references(lookup, [ref], PENJING_TREE)
    np.testing.assert_allclose(
        aggregate_gene_scores(dg), [d[n] for n in dg.index], atol=1e-10
    )
    compute_delta_deviation_from_parent(lookup, [ref], normalize, PENJING_TREE, mask)
    expected = [
        np.nan
        if nd.delta_deviation_from_parent is None
        else nd.delta_deviation_from_parent[ref]
        for nd in lookup.values()
    ]
    np.testing.assert_allclose(aggregate_gene_scores(delta), expected, atol=1e-9)
    if mask:
        assert delta.loc[ref].isna().all()
        valid = delta.dropna()
        assert len(valid) > 0
        for node_id, change in valid.iterrows():
            child = lookup[node_id].tree_node
            scale = child.tParent if normalize else 1.0
            np.testing.assert_allclose(
                change * scale,
                dg.loc[node_id] - dg.loc[child.parentNode.nodeId],
                atol=1e-10,
            )
    for table in [dg, delta]:
        left = aggregate_gene_scores(table, table.columns[::2], mode="contribution")
        right = aggregate_gene_scores(table, table.columns[1::2], mode="contribution")
        np.testing.assert_allclose(
            left + right, aggregate_gene_scores(table), atol=1e-10
        )


def test_hard_and_soft_gene_aggregation():
    scores = pd.DataFrame(
        [[2.0, -4.0, 8.0], [1.0, 3.0, -1.0], [np.nan] * 3],
        columns=["a", "b", "c"],
        index=["n", "m", "masked"],
    )
    # Soft uses all features. Hard uses the selected subset.
    np.testing.assert_allclose(aggregate_gene_scores(scores), [2, 1, np.nan])
    w = pd.Series({"c": 3.0, "b": 2.0, "a": 1.0})
    np.testing.assert_allclose(
        aggregate_gene_scores(scores, weights=w), [3, 4 / 6, np.nan]
    )
    np.testing.assert_allclose(
        aggregate_gene_scores(scores, ["c", "a"]), [5, 0, np.nan]
    )
    for weights in [w, [3.0, 1.0], {"a": 1.0, "c": 3.0}]:
        np.testing.assert_allclose(
            aggregate_gene_scores(scores, ["c", "a"], weights), [6.5, -0.5, np.nan]
        )
    left = aggregate_gene_scores(scores, weights=[1, 0.25, 0.5], mode="contribution")
    right = aggregate_gene_scores(
        scores, ["b", "c"], weights=[0.75, 0.5], mode="contribution"
    )
    np.testing.assert_allclose(left, [5 / 3, 1.25 / 3, np.nan])
    np.testing.assert_allclose(left + right, aggregate_gene_scores(scores))
    assert left.index.equals(scores.index)


def test_gene_aggregation_rejects_ambiguous_input():
    scores = pd.DataFrame([[2.0, -4.0]], columns=["a", "b"])
    for weights in [[1.0], [-1.0, 1.0], [np.nan, 1.0], [0.0, 0.0], {"a": 1.0}]:
        with pytest.raises(ValueError):
            aggregate_gene_scores(scores, weights=weights)
    with pytest.raises(KeyError):
        aggregate_gene_scores(scores, ["unknown"])
    with pytest.raises(ValueError, match="named weights"):
        aggregate_gene_scores(scores, {"a", "b"}, [1, 2])
    with pytest.raises(KeyError):
        aggregate_gene_scores(scores, weights={"a": 1.0, "b": 1.0, "z": 1.0})
    for genes in [[], ["a", "a"]]:
        with pytest.raises(ValueError):
            aggregate_gene_scores(scores, genes)


def test_gene_pair_batches_and_single_reference(rerooted_tree_and_lookup):
    from itertools import combinations

    _, lookup = rerooted_tree_and_lookup
    out = BonsaiOutput(PENJING_TREE)
    nodes = list(lookup)[12:2:-2]
    batches = list(iter_gene_convergence_pairs(out, nodes, batch_size=4))
    assert [len(batch) for batch in batches] == [4, 4, 2]
    pairs = pd.concat(batches)
    assert pairs.index.tolist() == list(combinations(nodes, 2))
    dg = compute_gene_convergence(out, nodes[0], node_ids=nodes[1:])
    np.testing.assert_allclose(pairs.loc[nodes[0]], dg, atol=1e-12)
    np.testing.assert_allclose(
        aggregate_gene_scores(pairs),
        [deviation(a, b) for a, b in pairs.index],
        atol=1e-10,
    )
    with pytest.raises(ValueError, match="unique"):
        next(iter_gene_convergence_pairs(out, [nodes[0]] * 2))


def test_delta_only_uses_local_distances(rerooted_tree_and_lookup):
    _, lookup = rerooted_tree_and_lookup
    out = BonsaiOutput(PENJING_TREE)
    leaves = [n for n, nd in lookup.items() if nd.tree_node.isLeaf]
    x, z = leaves[:2]
    y = lookup[z].tree_node.parentNode.nodeId
    calls = []

    def distance(a, b):
        calls.append((a, b))
        return out.posterior_distance_by_feature(a, b)

    local = SimpleNamespace(
        feature_ids=out.feature_ids,
        n_features=out.n_features,
        posterior_distance_by_feature=distance,
    )
    delta = compute_gene_delta_convergence(lookup, local, x, branch_ids=[z])
    assert set(calls) == {(x, y), (x, z), (y, z)}
    np.testing.assert_allclose(
        delta.loc[z],
        out.convergence_by_feature(x, z) - out.convergence_by_feature(x, y),
        atol=1e-11,
    )


def test_selected_gene_and_module_pair_scores(rerooted_tree_and_lookup):
    _, lookup = rerooted_tree_and_lookup
    out = BonsaiOutput(PENJING_TREE)
    nodes = list(lookup)[7:1:-1]
    genes = out.feature_ids[3:10:2][::-1]
    pairs = compute_pairwise_gene_convergence
    full = pairs(out, nodes, batch_size=4)
    assert full.node_ids == nodes
    assert full.values.shape == (15, out.n_features)
    selected = pairs(out, nodes, genes=genes, batch_size=3)
    assert selected.columns == genes
    table = pd.DataFrame(full.values, columns=full.columns)
    np.testing.assert_allclose(selected.values, table[genes], atol=1e-12)
    mean = pairs(out, nodes, genes=genes, aggregate="mean")
    assert mean.values.shape == (15, 1)
    np.testing.assert_allclose(mean.values[:, 0], table[genes].mean(axis=1), atol=1e-12)

    weights = dict(zip(genes, [1, 2, 3, 4]))
    modules = {"hard": genes[1:], "weighted": weights}
    for mode in ["mean", "contribution"]:
        result = pairs(out, nodes, gene_sets=modules, aggregate=mode, batch_size=4)
        assert result.columns == ["hard", "weighted"]
        expected = np.column_stack(
            [
                aggregate_gene_scores(table, genes[1:], mode=mode),
                aggregate_gene_scores(table, genes, weights, mode=mode),
            ]
        )
        np.testing.assert_allclose(result.values, expected, atol=1e-12)
        batches = iter_gene_convergence_pairs(
            out, nodes, gene_sets=modules, aggregate=mode, batch_size=2
        )
        np.testing.assert_allclose(pd.concat(batches).values, expected, atol=1e-12)
        ref = compute_gene_convergence(
            out, nodes[0], node_ids=nodes[1:], gene_sets=modules, aggregate=mode
        )
        np.testing.assert_allclose(ref.values, expected[: len(nodes) - 1], atol=1e-12)
    w = np.linspace(0.1, 0.9, out.n_features)
    soft = pairs(out, nodes, weights=w)
    np.testing.assert_allclose(
        soft.values[:, 0], np.average(full.values, axis=1, weights=w), atol=1e-12
    )
    with pytest.raises(KeyError):
        pairs(out, nodes, genes=["absent"])
    with pytest.raises(ValueError):
        pairs(out, nodes, genes=genes, gene_sets=modules)
