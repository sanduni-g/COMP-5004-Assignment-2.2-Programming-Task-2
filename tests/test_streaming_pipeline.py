"""Pipeline / FeatureUnion partial_fit with streaming transformers and the tree."""

import numpy as np
import pytest

from numcompute_stream.pipeline import FeatureUnion, Pipeline
from numcompute_stream.preprocessing import MinMaxScaler, SimpleImputer, StandardScaler
from numcompute_stream.tree import DecisionTreeClassifier, NotFittedError


def make_data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(0, 1, size=(n, 3)) + y[:, None] * 4.0
    return X, y


def test_pipeline_partial_fit_scaler_then_tree():
    X, y = make_data()
    pipe = Pipeline([("scale", StandardScaler()),
                     ("model", DecisionTreeClassifier(max_depth=3, buffer_size=100))])
    for i in range(0, 300, 50):
        pipe.partial_fit(X[i:i + 50], y[i:i + 50])
    assert pipe.steps[1][1].n_retrains_ == 3
    assert (pipe.predict(X) == y).mean() > 0.95


def test_pipeline_predict_before_buffer_full_raises():
    X, y = make_data(60)
    pipe = Pipeline([("scale", StandardScaler()),
                     ("model", DecisionTreeClassifier(buffer_size=500))])
    pipe.partial_fit(X, y)
    with pytest.raises(NotFittedError):
        pipe.predict(X)


def test_pipeline_scaler_statistics_updated_every_chunk():
    X, y = make_data(100)
    scaler = StandardScaler()
    pipe = Pipeline([("scale", scaler), ("model", DecisionTreeClassifier(buffer_size=1000))])
    pipe.partial_fit(X[:50], y[:50])
    first_mean = scaler.mean_.copy()
    pipe.partial_fit(X[50:], y[50:])
    assert not np.allclose(first_mean, scaler.mean_)
    np.testing.assert_allclose(scaler.mean_, X.mean(axis=0))


def test_pipeline_imputer_scaler_tree_handles_nan_chunks():
    X, y = make_data(200, seed=1)
    X[::9, 0] = np.nan
    pipe = Pipeline([("imp", SimpleImputer("mean")), ("scale", MinMaxScaler()),
                     ("model", DecisionTreeClassifier(max_depth=3, buffer_size=100))])
    for i in range(0, 200, 40):
        pipe.partial_fit(X[i:i + 40], y[i:i + 40])
    assert np.isfinite(pipe.predict(X)).all()


def test_pipeline_partial_fit_requires_y_for_estimator():
    pipe = Pipeline([("scale", StandardScaler()), ("model", DecisionTreeClassifier())])
    with pytest.raises(ValueError, match="y is required"):
        pipe.partial_fit(np.ones((3, 2)))


def test_pipeline_names_step_without_partial_fit():
    class Plain:
        def fit(self, X): return self
        def transform(self, X): return X

    pipe = Pipeline([("plain", Plain()), ("model", DecisionTreeClassifier())])
    with pytest.raises(TypeError, match="'plain'"):
        pipe.partial_fit(np.ones((3, 2)), [0, 1, 0])


def test_pipeline_transformer_only_partial_fit():
    pipe = Pipeline([("a", StandardScaler()), ("b", MinMaxScaler())])
    pipe.partial_fit([[1.0], [3.0]]).partial_fit([[5.0]])
    out = pipe.transform([[3.0]])
    assert out.shape == (1, 1) and np.isfinite(out).all()


def test_feature_union_partial_fit_updates_all_branches():
    fu = FeatureUnion([("std", StandardScaler()), ("mm", MinMaxScaler())])
    fu.partial_fit([[1.0], [2.0]]).partial_fit([[3.0], [4.0]])
    out = fu.transform([[2.5]])
    np.testing.assert_allclose(out, [[0.0, 0.5]])


def test_feature_union_branch_without_partial_fit_raises():
    class Plain:
        def fit(self, X): return self
        def transform(self, X): return X

    with pytest.raises(TypeError, match="'p'"):
        FeatureUnion([("p", Plain())]).partial_fit(np.ones((2, 1)))
