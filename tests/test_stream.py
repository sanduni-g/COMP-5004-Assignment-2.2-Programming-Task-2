"""Tests for numcompute_stream.stream (StreamTrainer and stream_chunks)."""

import logging

import numpy as np
import pytest

from numcompute_stream.pipeline import Pipeline
from numcompute_stream.preprocessing import SimpleImputer, StandardScaler
from numcompute_stream.stream import StreamTrainer, stream_chunks
from numcompute_stream.tree import DecisionTreeClassifier


def make_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, 3)) + y[:, None] * 4.0
    return X, y


# ----------------------------------------------------------- stream_chunks
def test_stream_chunks_sizes_and_content():
    X = np.arange(14.0).reshape(7, 2)
    y = np.arange(7)
    chunks = list(stream_chunks(X, y, 3))
    assert [len(c[1]) for c in chunks] == [3, 3, 1]
    np.testing.assert_array_equal(np.vstack([c[0] for c in chunks]), X)
    np.testing.assert_array_equal(np.concatenate([c[1] for c in chunks]), y)


def test_stream_chunks_shuffle_is_seeded_and_a_permutation():
    X = np.arange(20.0).reshape(10, 2)
    y = np.arange(10)
    a = np.concatenate([c[1] for c in stream_chunks(X, y, 4, shuffle=True, seed=1)])
    b = np.concatenate([c[1] for c in stream_chunks(X, y, 4, shuffle=True, seed=1)])
    np.testing.assert_array_equal(a, b)
    assert sorted(a) == list(range(10)) and not np.array_equal(a, y)


@pytest.mark.parametrize("size", [0, -1, 2.5])
def test_stream_chunks_rejects_bad_chunk_size(size):
    with pytest.raises(ValueError, match="chunk_size"):
        next(stream_chunks(np.ones((3, 1)), np.ones(3), size))


def test_stream_chunks_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="Expected X"):
        next(stream_chunks(np.ones((3, 1)), np.ones(2), 1))


# ------------------------------------------------------------ construction
def test_trainer_validates_model_and_window():
    with pytest.raises(TypeError, match="partial_fit"):
        StreamTrainer(object())
    with pytest.raises(ValueError, match="rolling_window"):
        StreamTrainer(DecisionTreeClassifier(), rolling_window=0)


# -------------------------------------------------------------- protocol
def test_first_chunk_is_unscored_and_nan():
    X, y = make_data()
    trainer = StreamTrainer(DecisionTreeClassifier(buffer_size=100))
    rec = trainer.process_chunk(X[:50], y[:50])
    assert rec["scored"] is False and np.isnan(rec["accuracy"])
    assert np.isnan(rec["cumulative_accuracy"])
    assert rec["retrained"] is False and rec["buffered"] == 50


def test_test_then_train_order_scores_before_updating():
    X, y = make_data()
    tree = DecisionTreeClassifier(buffer_size=100)
    trainer = StreamTrainer(tree)
    trainer.process_chunk(X[:100], y[:100])  # retrains at the end of this chunk
    rec = trainer.process_chunk(X[100:150], y[100:150])
    expected = float(np.mean(tree.predict(X[100:150]) == y[100:150]))  # tree unchanged: buffer < 100
    assert rec["scored"] and rec["accuracy"] == pytest.approx(expected)


def test_cumulative_accuracy_is_weighted_by_samples():
    class Fixed:
        """Predicts 1 always, so accuracy equals the share of ones."""
        def partial_fit(self, X, y): return self
        def predict(self, X): return np.ones(len(X), dtype=int)

    trainer = StreamTrainer(Fixed())
    trainer.process_chunk(np.zeros((2, 1)), [1, 1])   # 2/2 right
    trainer.process_chunk(np.zeros((4, 1)), [0, 0, 0, 1])  # 1/4 right
    rec = trainer.history[-1]
    assert rec["accuracy"] == pytest.approx(0.25)
    assert rec["cumulative_accuracy"] == pytest.approx(3 / 6)


def test_rolling_accuracy_only_sees_recent_samples():
    class Fixed:
        def partial_fit(self, X, y): return self
        def predict(self, X): return np.ones(len(X), dtype=int)

    trainer = StreamTrainer(Fixed(), rolling_window=4)
    trainer.process_chunk(np.zeros((4, 1)), [0, 0, 0, 0])
    trainer.process_chunk(np.zeros((4, 1)), [1, 1, 1, 1])
    assert trainer.history[-1]["rolling_accuracy"] == 1.0
    assert trainer.history[-1]["cumulative_accuracy"] == 0.5


def test_retrain_flags_and_counts_follow_buffer_size():
    X, y = make_data(400)
    trainer = StreamTrainer(DecisionTreeClassifier(buffer_size=100))
    trainer.run(stream_chunks(X, y, 50))
    flags = [r["retrained"] for r in trainer.history]
    assert flags == [False, True] * 4
    assert trainer.summary()["n_retrains"] == 4
    assert trainer.history[-1]["buffered"] == 0


def test_fit_chunk_without_scoring_logs_nan_scores():
    X, y = make_data()
    trainer = StreamTrainer(DecisionTreeClassifier(buffer_size=10))
    rec = trainer.fit_chunk(X[:20], y[:20])
    assert not rec["scored"] and np.isnan(rec["score_time_s"])


def test_score_chunk_returns_accuracy_and_nan_when_untrained():
    X, y = make_data()
    tree = DecisionTreeClassifier(buffer_size=50)
    trainer = StreamTrainer(tree)
    assert np.isnan(trainer.score_chunk(X[:10], y[:10]))
    tree.partial_fit(X[:60], y[:60])
    assert trainer.score_chunk(X[60:80], y[60:80]) > 0.9


def test_pipeline_with_imputer_scaler_tree_learns_the_stream():
    X, y = make_data(600, seed=2)
    X[::11, 1] = np.nan
    pipe = Pipeline([("imp", SimpleImputer("mean")), ("scale", StandardScaler()),
                     ("model", DecisionTreeClassifier(max_depth=4, buffer_size=100))])
    trainer = StreamTrainer(pipe).run(stream_chunks(X, y, 50))
    s = trainer.summary()
    assert s["n_chunks"] == 12 and s["n_samples"] == 600 and s["n_retrains"] == 6
    assert s["cumulative_accuracy"] > 0.9


def test_string_labels_work_end_to_end():
    X, y = make_data(300, seed=3)
    labels = np.where(y == 1, "yes", "no")
    trainer = StreamTrainer(DecisionTreeClassifier(buffer_size=60)).run(stream_chunks(X, labels, 30))
    assert trainer.summary()["cumulative_accuracy"] > 0.9


# ------------------------------------------------------- logging / results
def test_history_arrays_and_summary_agree():
    X, y = make_data()
    trainer = StreamTrainer(DecisionTreeClassifier(buffer_size=100)).run(stream_chunks(X, y, 50))
    h = trainer.get_history()
    assert all(v.shape == (8,) for v in h.values())
    assert h["n_samples_seen"][-1] == 400
    s = trainer.summary()
    assert s["total_fit_time_s"] == pytest.approx(h["fit_time_s"].sum())
    assert s["cumulative_accuracy"] == h["cumulative_accuracy"][-1]


def test_memory_tracking_can_be_disabled():
    X, y = make_data(100)
    on = StreamTrainer(DecisionTreeClassifier(buffer_size=50)).process_chunk(X, y)
    off = StreamTrainer(DecisionTreeClassifier(buffer_size=50), track_memory=False).process_chunk(X, y)
    assert on["memory_peak_bytes"] > 0 and np.isnan(off["memory_peak_bytes"])


def test_each_chunk_is_logged_through_the_logger(caplog):
    X, y = make_data(100)
    trainer = StreamTrainer(DecisionTreeClassifier(buffer_size=50))
    with caplog.at_level(logging.INFO, logger="numcompute_stream.stream"):
        trainer.run(stream_chunks(X, y, 50))
    assert len([r for r in caplog.records if r.message.startswith("chunk ")]) == 2


def test_empty_summary_and_reset():
    trainer = StreamTrainer(DecisionTreeClassifier())
    assert trainer.get_history() == {}
    assert trainer.summary()["n_chunks"] == 0
    X, y = make_data(50)
    trainer.process_chunk(X, y)
    trainer.reset()
    assert trainer.history == [] and trainer.n_samples_seen_ == 0


# ------------------------------------------------------------ validation
def test_chunk_validation_errors():
    trainer = StreamTrainer(DecisionTreeClassifier())
    with pytest.raises(ValueError, match="2-D"):
        trainer.fit_chunk(np.ones(3), np.ones(3))
    with pytest.raises(ValueError, match="1-D"):
        trainer.fit_chunk(np.ones((3, 1)), np.ones((3, 1)))
    with pytest.raises(ValueError, match="inconsistent"):
        trainer.score_chunk(np.ones((3, 1)), np.ones(2))
    with pytest.raises(ValueError, match="empty"):
        trainer.process_chunk(np.empty((0, 2)), np.empty(0))
    assert trainer.n_chunks_ == 0
