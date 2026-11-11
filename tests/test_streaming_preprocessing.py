"""Streaming (partial_fit) behaviour of the preprocessing transformers."""

import numpy as np
import pytest

from numcompute_stream.preprocessing import (
    Imputer,
    MinMaxScaler,
    OneHotEncoder,
    SimpleImputer,
    StandardScaler,
)


def chunks(X, size):
    return [X[i:i + size] for i in range(0, len(X), size)]


# ---------------------------------------------------------- StandardScaler
def test_standard_scaler_hand_computed_two_chunks():
    sc = StandardScaler()
    sc.partial_fit([[1.0], [2.0]]).partial_fit([[3.0], [4.0]])
    # values 1..4: mean 2.5, population variance 1.25
    np.testing.assert_allclose(sc.mean_, [2.5])
    np.testing.assert_allclose(sc.scale_, [np.sqrt(1.25)])
    assert list(sc.n_samples_seen_) == [4]


def test_standard_scaler_streaming_matches_fit_on_all_data():
    X = np.random.default_rng(0).normal(5, 3, size=(103, 4))
    streamed = StandardScaler()
    for c in chunks(X, 10):
        streamed.partial_fit(c)
    batch = StandardScaler().fit(X)
    np.testing.assert_allclose(streamed.mean_, batch.mean_)
    np.testing.assert_allclose(streamed.scale_, batch.scale_)


def test_standard_scaler_stable_with_large_offset():
    X = 1e9 + np.array([[0.0], [1.0], [2.0], [3.0]])
    sc = StandardScaler()
    for c in chunks(X, 1):
        sc.partial_fit(c)
    np.testing.assert_allclose(sc.scale_, [np.sqrt(1.25)], rtol=1e-6)


def test_standard_scaler_zero_variance_chunk_keeps_scale_one():
    sc = StandardScaler().partial_fit(np.full((5, 2), 7.0))
    np.testing.assert_array_equal(sc.scale_, [1.0, 1.0])
    np.testing.assert_array_equal(sc.transform(np.full((1, 2), 7.0)), [[0.0, 0.0]])


def test_standard_scaler_nan_ignored_per_feature():
    sc = StandardScaler().partial_fit([[1.0, np.nan], [3.0, np.nan]])
    sc.partial_fit([[np.nan, 5.0], [5.0, 7.0]])
    np.testing.assert_allclose(sc.mean_, [3.0, 6.0])
    assert list(sc.n_samples_seen_) == [3, 2]


def test_standard_scaler_all_nan_chunk_and_empty_chunk_are_noops():
    sc = StandardScaler().partial_fit([[1.0], [3.0]])
    before = (sc.mean_.copy(), sc.scale_.copy())
    sc.partial_fit([[np.nan]]).partial_fit(np.empty((0, 1)))
    np.testing.assert_array_equal(sc.mean_, before[0])
    np.testing.assert_array_equal(sc.scale_, before[1])


def test_standard_scaler_partial_fit_continues_after_fit():
    sc = StandardScaler().fit([[1.0], [2.0]]).partial_fit([[3.0], [4.0]])
    np.testing.assert_allclose(sc.mean_, [2.5])
    np.testing.assert_allclose(sc.scale_, [np.sqrt(1.25)])


def test_standard_scaler_partial_fit_feature_mismatch_raises():
    sc = StandardScaler().partial_fit(np.ones((2, 3)))
    with pytest.raises(ValueError, match="Expected shape"):
        sc.partial_fit(np.ones((2, 2)))


# ------------------------------------------------------------ MinMaxScaler
def test_minmax_partial_fit_tracks_extremes_across_chunks():
    sc = MinMaxScaler().partial_fit([[1.0], [3.0]]).partial_fit([[-1.0], [2.0]])
    np.testing.assert_array_equal(sc.data_min_, [-1.0])
    np.testing.assert_array_equal(sc.data_max_, [3.0])
    np.testing.assert_allclose(sc.transform([[1.0]]), [[0.5]])


def test_minmax_streaming_matches_fit_and_ignores_nan():
    X = np.random.default_rng(1).normal(size=(50, 3))
    X[::7, 1] = np.nan
    streamed = MinMaxScaler((-1, 1))
    for c in chunks(X, 8):
        streamed.partial_fit(c)
    batch = MinMaxScaler((-1, 1)).fit(X)
    np.testing.assert_allclose(streamed.scale_, batch.scale_)
    np.testing.assert_allclose(streamed.min_, batch.min_)


def test_minmax_column_nan_in_first_chunk_then_values():
    sc = MinMaxScaler().partial_fit([[np.nan, 1.0]]).partial_fit([[4.0, 3.0]])
    np.testing.assert_array_equal(sc.data_min_, [4.0, 1.0])
    np.testing.assert_array_equal(sc.data_max_, [4.0, 3.0])


# ----------------------------------------------------------- SimpleImputer
def test_imputer_mean_updates_on_the_fly():
    imp = SimpleImputer("mean").partial_fit([[1.0], [np.nan], [3.0]])
    np.testing.assert_allclose(imp.statistics_, [2.0])
    imp.partial_fit([[8.0], [np.nan]])
    np.testing.assert_allclose(imp.statistics_, [4.0])  # (1+3+8)/3
    np.testing.assert_array_equal(imp.transform([[np.nan]]), [[4.0]])


def test_imputer_median_streaming_exact_below_cap():
    imp = SimpleImputer("median")
    imp.partial_fit([[1.0], [100.0]]).partial_fit([[2.0], [np.nan]])
    np.testing.assert_allclose(imp.statistics_, [2.0])  # median of 1, 2, 100


def test_imputer_median_window_forgets_old_values():
    imp = SimpleImputer("median", max_samples=3)
    imp.partial_fit([[1000.0], [1000.0], [1000.0]]).partial_fit([[1.0], [2.0], [3.0]])
    np.testing.assert_allclose(imp.statistics_, [2.0])


def test_imputer_all_nan_uses_fill_value_until_data_arrives():
    imp = SimpleImputer("mean", fill_value=-1.0).partial_fit([[np.nan], [np.nan]])
    np.testing.assert_array_equal(imp.statistics_, [-1.0])
    imp.partial_fit([[6.0]])
    np.testing.assert_array_equal(imp.statistics_, [6.0])


def test_imputer_alias_and_validation():
    assert Imputer is SimpleImputer
    with pytest.raises(ValueError, match="max_samples"):
        SimpleImputer(max_samples=0)


def test_imputer_streaming_matches_fit():
    X = np.random.default_rng(2).normal(size=(40, 3))
    X[::5, 0] = np.nan
    streamed = SimpleImputer("mean")
    for c in chunks(X, 7):
        streamed.partial_fit(c)
    np.testing.assert_allclose(streamed.statistics_, SimpleImputer("mean").fit(X).statistics_)


# ------------------------------------------------------------ OneHotEncoder
def test_onehot_partial_fit_expands_categories_in_sorted_order():
    enc = OneHotEncoder(handle_unknown="ignore").partial_fit([["b"], ["a"]])
    assert enc.n_output_features_ == 2
    enc.partial_fit([["c"], ["a"]])
    assert list(enc.categories_[0]) == ["a", "b", "c"]
    np.testing.assert_array_equal(enc.transform([["c"], ["a"]]), [[0, 0, 1], [1, 0, 0]])


def test_onehot_streaming_matches_fit_multi_feature():
    X = np.array([["x", "p"], ["y", "q"], ["x", "r"], ["z", "p"]])
    streamed = OneHotEncoder()
    for c in chunks(X, 1):
        streamed.partial_fit(c)
    batch = OneHotEncoder().fit(X)
    np.testing.assert_array_equal(streamed.transform(X), batch.transform(X))


def test_onehot_partial_fit_rejects_type_switch_nan_and_bad_width():
    enc = OneHotEncoder().partial_fit([["a"], ["b"]])
    with pytest.raises(ValueError, match="text"):
        enc.partial_fit([[1.0]])
    num = OneHotEncoder().partial_fit([[1.0], [2.0]])
    with pytest.raises(ValueError, match="NaN"):
        num.partial_fit([[np.nan]])
    with pytest.raises(ValueError, match="Expected shape"):
        enc.partial_fit([["a", "b"]])


def test_onehot_partial_fit_empty_chunk_is_noop():
    enc = OneHotEncoder().partial_fit([[1], [2]])
    enc.partial_fit(np.empty((0, 1), dtype=int))
    assert enc.n_output_features_ == 2


def test_onehot_unseen_category_errors_until_learned():
    enc = OneHotEncoder().partial_fit([["a"]])
    with pytest.raises(ValueError):
        enc.transform([["b"]])
    enc.partial_fit([["b"]])
    np.testing.assert_array_equal(enc.transform([["b"]]), [[0, 1]])
