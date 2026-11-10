"""Tests for numcompute_stream.tree (fit, edge cases and buffered streaming)."""

import numpy as np
import pytest

from numcompute_stream.tree import DecisionTreeClassifier, NotFittedError, _impurity


def make_blobs(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X0 = rng.normal(-2, 0.5, size=(n // 2, 2))
    X1 = rng.normal(2, 0.5, size=(n // 2, 2))
    X = np.vstack([X0, X1])
    y = np.r_[np.zeros(n // 2, dtype=int), np.ones(n // 2, dtype=int)]
    perm = rng.permutation(n)
    return X[perm], y[perm]


# ---------------------------------------------------------------- impurity
def test_gini_pure_and_balanced():
    assert _impurity(np.array([5.0, 0.0]), "gini") == 0.0
    assert _impurity(np.array([3.0, 3.0]), "gini") == pytest.approx(0.5)


def test_entropy_pure_and_balanced():
    assert _impurity(np.array([5.0, 0.0]), "entropy") == 0.0
    assert _impurity(np.array([4.0, 4.0]), "entropy") == pytest.approx(1.0)


def test_impurity_empty_row_is_zero():
    assert _impurity(np.array([0.0, 0.0]), "gini") == 0.0


# ------------------------------------------------------------------ fit
def test_fit_separable_data_perfect_accuracy():
    X, y = make_blobs()
    tree = DecisionTreeClassifier().fit(X, y)
    assert tree.score(X, y) == 1.0


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_both_criteria_learn_xor(criterion):
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 5, dtype=float)
    y = np.array([0, 1, 1, 0] * 5)
    tree = DecisionTreeClassifier(criterion=criterion).fit(X, y)
    assert tree.score(X, y) == 1.0


def test_hand_computed_threshold_is_midpoint():
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([0, 0, 1, 1])
    tree = DecisionTreeClassifier().fit(X, y)
    assert tree.root_.feature == 0
    assert tree.root_.threshold == pytest.approx(2.5)
    assert tree.get_depth() == 1 and tree.get_n_nodes() == 3


def test_max_depth_limits_tree():
    X, y = make_blobs(400, seed=1)
    y = (X[:, 0] * X[:, 1] > 0).astype(int)
    for d in (0, 1, 2):
        assert DecisionTreeClassifier(max_depth=d).fit(X, y).get_depth() <= d


def test_min_samples_split_prevents_splitting():
    X = np.arange(6, dtype=float).reshape(-1, 1)
    y = np.array([0, 0, 0, 1, 1, 1])
    tree = DecisionTreeClassifier(min_samples_split=10).fit(X, y)
    assert tree.get_depth() == 0


def test_string_labels_and_class_order():
    X = np.array([[0.0], [1.0], [10.0], [11.0]])
    y = np.array(["cat", "cat", "dog", "dog"])
    tree = DecisionTreeClassifier().fit(X, y)
    assert list(tree.classes_) == ["cat", "dog"]
    assert list(tree.predict([[0.5], [10.5]])) == ["cat", "dog"]


def test_single_class_data():
    X = np.random.default_rng(0).normal(size=(10, 3))
    tree = DecisionTreeClassifier().fit(X, np.full(10, 7))
    assert list(tree.predict(X)) == [7] * 10
    assert tree.get_depth() == 0


def test_constant_features_make_a_leaf_with_majority_vote():
    X = np.ones((6, 2))
    y = np.array([0, 1, 1, 1, 0, 1])
    tree = DecisionTreeClassifier().fit(X, y)
    assert tree.get_depth() == 0
    assert list(tree.predict(X)) == [1] * 6


def test_tie_resolution_is_deterministic_and_prefers_lowest_feature():
    X = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
    y = np.array([0, 0, 1, 1])
    tree = DecisionTreeClassifier().fit(X, y)
    assert tree.root_.feature == 0


def test_class_count_tie_predicts_lowest_class():
    X = np.ones((4, 1))
    y = np.array([3, 3, 5, 5])
    assert DecisionTreeClassifier().fit(X, y).predict([[1.0]])[0] == 3


def test_nan_features_are_imputed_with_median():
    X = np.array([[1.0], [2.0], [np.nan], [9.0], [10.0], [11.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    tree = DecisionTreeClassifier().fit(X, y)
    assert np.isfinite(tree.predict(X)).all()
    assert tree.predict([[np.nan]]).shape == (1,)


def test_all_nan_column_does_not_crash():
    X = np.column_stack([np.full(6, np.nan), np.arange(6.0)])
    y = np.array([0, 0, 0, 1, 1, 1])
    assert DecisionTreeClassifier().fit(X, y).score(X, y) == 1.0


def test_predict_proba_rows_sum_to_one():
    X, y = make_blobs()
    tree = DecisionTreeClassifier(max_depth=1).fit(X, y)
    proba = tree.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_max_features_options_run_and_are_reproducible():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(100, 9))
    y = (X[:, 4] > 0).astype(int)
    for mf in ("sqrt", "log2", 3, 0.5):
        a = DecisionTreeClassifier(max_features=mf, random_state=0).fit(X, y).predict(X)
        b = DecisionTreeClassifier(max_features=mf, random_state=0).fit(X, y).predict(X)
        assert np.array_equal(a, b)


# ------------------------------------------------------------ validation
@pytest.mark.parametrize("kwargs", [
    {"criterion": "mse"}, {"max_depth": -1}, {"max_depth": 1.5},
    {"min_samples_split": 1}, {"buffer_size": 0}, {"max_features": "all"},
    {"max_features": 0}, {"max_features": 1.5},
])
def test_invalid_hyperparameters_raise(kwargs):
    with pytest.raises(ValueError):
        DecisionTreeClassifier(**kwargs)


def test_shape_and_type_errors():
    tree = DecisionTreeClassifier()
    with pytest.raises(ValueError, match="2-D"):
        tree.fit(np.arange(4.0), np.arange(4))
    with pytest.raises(ValueError, match="inconsistent"):
        tree.fit(np.ones((4, 2)), np.arange(3))
    with pytest.raises(ValueError, match="1-D"):
        tree.fit(np.ones((4, 2)), np.ones((4, 1)))
    with pytest.raises(TypeError, match="numeric"):
        tree.fit([["a", "b"]], [0])
    with pytest.raises(ValueError, match="empty"):
        tree.fit(np.empty((0, 2)), np.empty(0))
    with pytest.raises(ValueError, match="infinite"):
        tree.fit(np.array([[np.inf], [1.0]]), [0, 1])


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        DecisionTreeClassifier().predict(np.ones((2, 2)))


def test_predict_wrong_feature_count_raises():
    X, y = make_blobs()
    tree = DecisionTreeClassifier().fit(X, y)
    with pytest.raises(ValueError, match="features"):
        tree.predict(np.ones((3, 5)))


# ------------------------------------------------------ buffered streaming
def test_partial_fit_waits_for_buffer_to_fill():
    X, y = make_blobs(100)
    tree = DecisionTreeClassifier(buffer_size=60)
    tree.partial_fit(X[:30], y[:30])
    assert tree.n_retrains_ == 0 and tree.n_buffered_ == 30
    with pytest.raises(NotFittedError):
        tree.predict(X[:2])


def test_partial_fit_retrains_and_clears_buffer():
    X, y = make_blobs(100)
    tree = DecisionTreeClassifier(buffer_size=60)
    tree.partial_fit(X[:30], y[:30])
    tree.partial_fit(X[30:60], y[30:60])
    assert tree.n_retrains_ == 1 and tree.n_buffered_ == 0
    assert tree.predict(X[:5]).shape == (5,)


def test_oversized_chunk_triggers_immediate_retrain():
    X, y = make_blobs(100)
    tree = DecisionTreeClassifier(buffer_size=10).partial_fit(X, y)
    assert tree.n_retrains_ == 1 and tree.score(X, y) == 1.0


def test_between_retrains_predict_uses_last_tree():
    X, y = make_blobs(200)
    tree = DecisionTreeClassifier(buffer_size=100)
    tree.partial_fit(X[:100], y[:100])
    root_before = tree.root_
    before = tree.predict(X[100:120])
    tree.partial_fit(X[100:150], y[100:150])
    assert tree.root_ is root_before
    assert np.array_equal(tree.predict(X[100:120]), before)
    tree.partial_fit(X[150:], y[150:])
    assert tree.root_ is not root_before and tree.n_retrains_ == 2


def test_partial_fit_matches_fit_on_same_buffered_data():
    X, y = make_blobs(120, seed=5)
    streamed = DecisionTreeClassifier(buffer_size=120)
    for i in range(0, 120, 20):
        streamed.partial_fit(X[i:i + 20], y[i:i + 20])
    batch = DecisionTreeClassifier().fit(X, y)
    assert np.array_equal(streamed.predict(X), batch.predict(X))


def test_partial_fit_feature_mismatch_and_empty_chunk():
    tree = DecisionTreeClassifier(buffer_size=100)
    tree.partial_fit(np.ones((3, 2)), [0, 1, 0])
    with pytest.raises(ValueError, match="features"):
        tree.partial_fit(np.ones((3, 4)), [0, 1, 0])
    tree.partial_fit(np.empty((0, 2)), np.empty(0))
    assert tree.n_buffered_ == 3


def test_partial_fit_chunk_with_new_class_after_retrain():
    tree = DecisionTreeClassifier(buffer_size=4)
    tree.partial_fit(np.array([[0.0], [1.0], [10.0], [11.0]]), [0, 0, 1, 1])
    tree.partial_fit(np.array([[0.0], [10.0], [20.0], [21.0]]), [0, 1, 2, 2])
    assert list(tree.classes_) == [0, 1, 2]


def test_fit_clears_stream_buffer():
    tree = DecisionTreeClassifier(buffer_size=100)
    tree.partial_fit(np.ones((3, 1)), [0, 1, 0])
    tree.fit(np.array([[0.0], [1.0]]), [0, 1])
    assert tree.n_buffered_ == 0
