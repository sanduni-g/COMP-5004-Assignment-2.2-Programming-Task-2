"""Tests for numcompute_stream.benchmarking."""

import numpy as np
import pytest

from numcompute_stream import rank, sort_search, stats
from numcompute_stream.benchmarking import (
    _loop_average_rank,
    _loop_binary_search,
    _loop_column_vars,
    compare,
    format_table,
    time_function,
)


def test_time_function_returns_positive_seconds():
    assert time_function(sum, [1, 2, 3], repeat=2, number=3) > 0
    with pytest.raises(ValueError, match="repeat"):
        time_function(sum, [1], repeat=0)


def test_compare_rejects_implementations_that_disagree():
    row = compare("sum", lambda: sum([1, 2]), lambda: 3, repeat=1)
    assert set(row) == {"name", "vectorised", "loop", "speedup"}
    with pytest.raises(ValueError, match="differ"):
        compare("wrong", lambda: 3, lambda: 4, repeat=1)


def test_format_table_has_header_and_one_line_per_row():
    rows = [{"name": "demo", "vectorised": 0.001, "loop": 0.1, "speedup": 100.0}]
    lines = format_table(rows).splitlines()
    assert lines[0].startswith("| Benchmark |")
    assert lines[2] == "| demo | 1.000 | 100.000 | 100x |"


def test_loop_versions_match_numcompute():
    values = [30, 10, 20, 10, 30, 30]  # ties, unsorted
    assert _loop_average_rank(values) == rank.rank(values).tolist()
    X = [[1.0, 2.0], [3.0, 6.0], [5.0, 10.0]]
    np.testing.assert_allclose(_loop_column_vars(X), stats.var(X, axis=0))
    data, queries = [1, 3, 3, 3, 7, 9], [3, 4, 0, 10]  # first of duplicates, gaps, ends
    index, exists = sort_search.binary_search(data, queries)
    loop_index, loop_exists = _loop_binary_search(data, queries)
    np.testing.assert_array_equal(loop_index, index)
    np.testing.assert_array_equal(loop_exists, exists)


def test_loop_best_split_matches_vectorised_tree_split():
    from numcompute_stream.benchmarking import loop_best_split
    from numcompute_stream.tree import DecisionTreeClassifier, _impurity

    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 4))
    y = (X[:, 2] + 0.5 * rng.normal(size=80) > 0).astype(int)
    for criterion in ("gini", "entropy"):
        tree = DecisionTreeClassifier(criterion=criterion)
        tree.classes_ = np.array([0, 1])
        parent = float(_impurity(np.bincount(y).astype(float), criterion))
        vec = tree._best_split(X, y, parent)
        loop = loop_best_split(X.tolist(), y.tolist(), 2, criterion)
        assert vec[0] == loop[0]
        np.testing.assert_allclose(vec[1:], loop[1:])


def test_loop_best_split_pure_or_constant_data_returns_none():
    from numcompute_stream.benchmarking import loop_best_split

    assert loop_best_split([[1.0], [1.0], [1.0]], [0, 1, 0], 2) is None


def test_loop_predict_matches_vectorised_predict():
    from numcompute_stream.benchmarking import loop_predict
    from numcompute_stream.tree import DecisionTreeClassifier

    rng = np.random.default_rng(1)
    X = rng.normal(size=(120, 3))
    y = (X[:, 0] * X[:, 1] > 0).astype(int)
    tree = DecisionTreeClassifier(max_depth=4).fit(X, y)
    np.testing.assert_array_equal(loop_predict(tree, X), tree.predict(X))
