from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from bonsai_loop.gene_trend import lineage_expression, window_mean


@pytest.fixture
def lineage(tmp_path):
    # Vertex order differs from traversal order. Two nodes share the same t.
    names = ["leaf", "root", "branch", "cs_1"]
    lookup = {}
    for name, parent, length in [
        ("root", None, 0),
        ("branch", "root", 0.5),
        ("cs_1", "branch", 0),
        ("leaf", "branch", 1.5),
    ]:
        node = SimpleNamespace(
            nodeId=name,
            parentNode=lookup[parent].tree_node if parent else None,
            tParent=length,
        )
        lookup[name] = SimpleNamespace(tree_node=node)
    (tmp_path / "vertex_list.tsv").write_text(
        "index\tname\n" + "".join(f"{i}\t{name}\n" for i, name in enumerate(names))
    )
    x = np.array([[6, 3, 2], [3, 5, 7], [2, 0, 6], [0, 6, 8]], dtype=np.float64)
    np.save(tmp_path / "posterior_coords.npy", x)
    np.save(tmp_path / "posterior_coords_variances.npy", np.ones_like(x))
    output = SimpleNamespace(folder=tmp_path, feature_ids=["A (1)", "B (2)", "B (3)"])
    return lookup, output


def test_root_and_clade_baselines(lineage):
    path = lineage_expression(*lineage, "leaf", ["B (3)", "A"])
    assert path.index.tolist() == [("root", 0), ("branch", 0.5), ("leaf", 2)]
    assert path.columns.tolist() == ["B (3)", "A"]
    np.testing.assert_array_equal(path, [[0, 0], [-1, -1], [-5, 3]])
    sub = lineage_expression(*lineage, "leaf", ancestor_id="branch")
    assert sub.index.tolist() == [("branch", 0), ("leaf", 1.5)]
    np.testing.assert_array_equal(sub, [[0, 0, 0], [4, 3, -4]])
    absolute = lineage_expression(*lineage, "cs_1", "A", relative_to_start=False)
    np.testing.assert_array_equal(absolute["A"], [3, 2, 0])
    with pytest.raises(ValueError, match="not an ancestor"):
        lineage_expression(*lineage, "leaf", ancestor_id="cs_1")


def test_feature_selection(lineage):
    with pytest.raises(ValueError, match="ambiguous"):
        lineage_expression(*lineage, "leaf", ["B"])
    with pytest.raises(KeyError, match="missing"):
        lineage_expression(*lineage, "leaf", ["Z"])
    with pytest.raises(ValueError, match="same Bonsai feature"):
        lineage_expression(*lineage, "leaf", ["A", "A (1)"])


def test_half_open_windows_include_tied_nodes(lineage):
    path = lineage_expression(*lineage, "cs_1", ["A", "B (3)"])
    trends = window_mean(path, window_size=1, step_size=0.5)
    # At zero the tied nodes lie on the excluded upper edge.
    # At 0.5 the root lies on the included lower edge.
    assert trends.gene.tolist() == ["A", "B (3)"] * 2
    np.testing.assert_array_equal(trends.n, [1, 1, 3, 3])
    np.testing.assert_allclose(trends["mean"], [0, 0, -4 / 3, 0])
    np.testing.assert_allclose(trends.sd, [0, 0, np.sqrt(14 / 9), np.sqrt(2 / 3)])
    filtered = window_mean(path, window_size=1, step_size=0.5, min_n=2)
    pd.testing.assert_frame_equal(filtered, trends.iloc[2:].reset_index(drop=True))


def test_irregular_path_and_empty_windows(lineage):
    path = lineage_expression(*lineage, "leaf", ["A"])
    trend = window_mean(path, window_size=1, step_size=0.75)
    np.testing.assert_array_equal(trend.t, [0, 0.75, 2.25])
    np.testing.assert_array_equal(trend["mean"], [0, -1, 3])
    single = lineage_expression(*lineage, "root")
    empty = window_mean(single, window_size=1, step_size=0.1, min_n=2)
    assert empty.empty
    assert empty.columns.tolist() == ["t", "n", "gene", "mean", "sd"]
    with pytest.raises(ValueError, match="nondecreasing"):
        window_mean(path.iloc[::-1], window_size=1, step_size=1)


@pytest.mark.parametrize(
    "key,value", [("window_size", 0), ("step_size", np.inf), ("min_n", 0)]
)
def test_invalid_settings(lineage, key, value):
    path = lineage_expression(*lineage, "leaf")
    options = {"window_size": 0.2, "step_size": 0.01, key: value}
    with pytest.raises(ValueError, match=key):
        window_mean(path, **options)
