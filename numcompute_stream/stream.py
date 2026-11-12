"""Train and evaluate a streaming model chunk by chunk.

``StreamTrainer`` wraps any model (or ``Pipeline``) that has ``partial_fit`` and
``predict`` and runs the *test-then-train* (prequential) protocol that is
standard for online learning: every incoming chunk is first used to score the
current model, and only then used to update it. Each chunk produces one log
record (accuracy, cumulative and rolling accuracy, timings, memory), kept in
``history`` and also sent to the ``numcompute_stream.stream`` logger.

Example
-------
>>> trainer = StreamTrainer(DecisionTreeClassifier(max_depth=3, buffer_size=100))
>>> for X_chunk, y_chunk in stream_chunks(X, y, chunk_size=50):
...     trainer.process_chunk(X_chunk, y_chunk)
>>> trainer.summary()["cumulative_accuracy"]
"""

import logging
import time
import tracemalloc

import numpy as np

from .metrics import StreamingAccuracy, StreamingF1
from .preprocessing import NotFittedError as TransformerNotFittedError
from .tree import NotFittedError as TreeNotFittedError

__all__ = ["StreamTrainer", "stream_chunks"]

logger = logging.getLogger(__name__)

_NOT_READY = (TreeNotFittedError, TransformerNotFittedError)


def _check_chunk(X, y):
    """Validate one ``(X, y)`` chunk and return it as arrays."""
    X = np.asarray(X)
    y = np.asarray(y)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D (n_samples, n_features), got shape {X.shape}")
    if y.ndim != 1:
        raise ValueError(f"y must be 1-D (n_samples,), got shape {y.shape}")
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"X and y have inconsistent lengths: {X.shape[0]} vs {y.shape[0]}")
    if X.shape[0] == 0:
        raise ValueError("Chunk is empty; at least 1 sample is required")
    return X, y


def stream_chunks(X, y, chunk_size, shuffle=False, seed=None):
    """Split a dataset into consecutive chunks to simulate a data stream.

    Parameters
    ----------
    X : array_like, shape (n_samples, n_features)
    y : array_like, shape (n_samples,)
    chunk_size : int
        Samples per chunk (the last chunk may be smaller); must be >= 1.
    shuffle : bool, default False
        Shuffle the rows once before chunking (useful when the file is sorted
        by class, which would otherwise look like extreme concept drift).
    seed : int or None
        Seed for the shuffle.

    Yields
    ------
    (X_chunk, y_chunk) : shapes ``(<=chunk_size, n_features)`` and ``(<=chunk_size,)``

    Raises
    ------
    ValueError : invalid shapes or ``chunk_size < 1`` (raised on the first ``next``).

    Notes
    -----
    Time O(n) overall; each chunk is a view (or one fancy-indexed copy when shuffled).
    """
    if not isinstance(chunk_size, (int, np.integer)) or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive int, got {chunk_size!r}")
    X = np.asarray(X)
    y = np.asarray(y)
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError(
            f"Expected X of shape (n, d) and y of shape (n,), got {X.shape} and {y.shape}"
        )
    if shuffle:
        order = np.random.default_rng(seed).permutation(X.shape[0])
        X, y = X[order], y[order]
    for start in range(0, X.shape[0], chunk_size):
        yield X[start:start + chunk_size], y[start:start + chunk_size]


def _final_estimator(model):
    """The object that owns ``n_retrains_`` / ``n_buffered_`` (last pipeline step)."""
    return model.steps[-1][1] if hasattr(model, "steps") else model


class StreamTrainer:
    """Manage a streaming model, its metrics and a per-chunk log.

    Parameters
    ----------
    model : object
        Needs ``partial_fit(X, y)`` and ``predict(X)``; a ``Pipeline`` ending
        in an estimator qualifies.
    rolling_window : int, default 500
        Number of most recent samples for ``rolling_accuracy``.
    track_memory : bool, default True
        Record the peak Python memory allocated while fitting each chunk
        (via ``tracemalloc``; adds some overhead).

    Attributes
    ----------
    history : list of dict
        One record per chunk passed to ``fit_chunk``; see ``fit_chunk``.
    n_chunks_ : int
    n_samples_seen_ : int

    Raises
    ------
    TypeError : if ``model`` lacks ``partial_fit`` or ``predict``.
    ValueError : if ``rolling_window`` is not a positive int.

    Notes
    -----
    Typical use is ``process_chunk`` (score, then fit, one log record). The two
    halves are also available separately as ``score_chunk`` and ``fit_chunk``.
    Until the model's first retrain it cannot predict; such chunks are logged
    with ``scored=False`` and NaN accuracies, and do not affect the metrics.
    """

    def __init__(self, model, rolling_window=500, track_memory=True):
        for name in ("partial_fit", "predict"):
            if not callable(getattr(model, name, None)):
                raise TypeError(f"model must implement {name}(); got {type(model).__name__}")
        if not isinstance(rolling_window, (int, np.integer)) or rolling_window < 1:
            raise ValueError(f"rolling_window must be a positive int, got {rolling_window!r}")
        self.model = model
        self.rolling_window = int(rolling_window)
        self.track_memory = bool(track_memory)
        self.reset()

    def reset(self):
        """Clear the log and metrics (the model itself is left untouched)."""
        self._accuracy = StreamingAccuracy()
        self._rolling = StreamingAccuracy(window=self.rolling_window)
        self._f1 = StreamingF1(average="macro")
        self.history = []
        self.n_chunks_ = 0
        self.n_samples_seen_ = 0
        self._pending = None

    # ------------------------------------------------------------- scoring
    def score_chunk(self, X, y):
        """Score the *current* model on a chunk and update the running metrics.

        Parameters
        ----------
        X : array_like, shape (n_samples, n_features)
        y : array_like, shape (n_samples,)

        Returns
        -------
        float
            Accuracy of this chunk, or NaN if the model cannot predict yet.

        Raises
        ------
        ValueError : bad shapes, or an empty chunk.
        """
        X, y = _check_chunk(X, y)
        start = time.perf_counter()
        try:
            y_pred = self.model.predict(X)
        except _NOT_READY:
            self._pending = {"scored": False, "accuracy": np.nan,
                             "score_time_s": time.perf_counter() - start}
            return float("nan")
        elapsed = time.perf_counter() - start
        y_pred = np.asarray(y_pred)
        self._accuracy.update(y, y_pred)
        self._rolling.update(y, y_pred)
        self._f1.update(y, y_pred)
        acc = float(np.mean(y_pred == y))
        self._pending = {"scored": True, "accuracy": acc, "score_time_s": elapsed}
        return acc

    # ------------------------------------------------------------ training
    def fit_chunk(self, X, y):
        """Update the model with a chunk and append one record to ``history``.

        If ``score_chunk`` was called just before, its results are merged into
        the same record.

        Returns
        -------
        dict
            The new log record with keys ``chunk``, ``n_samples``,
            ``n_samples_seen``, ``scored``, ``accuracy``, ``cumulative_accuracy``,
            ``rolling_accuracy``, ``macro_f1``, ``fit_time_s``, ``score_time_s``,
            ``memory_peak_bytes`` (NaN if ``track_memory`` is off), ``retrained``,
            ``n_retrains`` (0 for models without ``n_retrains_``) and ``buffered``.

        Raises
        ------
        ValueError : bad shapes, or an empty chunk.
        """
        X, y = _check_chunk(X, y)
        est = _final_estimator(self.model)
        before = getattr(est, "n_retrains_", 0)

        started_tracing = False
        if self.track_memory:
            if not tracemalloc.is_tracing():
                tracemalloc.start()
                started_tracing = True
            tracemalloc.reset_peak()
        start = time.perf_counter()
        self.model.partial_fit(X, y)
        fit_time = time.perf_counter() - start
        peak = float("nan")
        if self.track_memory:
            peak = float(tracemalloc.get_traced_memory()[1])
            if started_tracing:
                tracemalloc.stop()

        pending = self._pending or {"scored": False, "accuracy": np.nan, "score_time_s": np.nan}
        self._pending = None
        scored = pending["scored"]
        self.n_samples_seen_ += X.shape[0]
        after = getattr(est, "n_retrains_", 0)
        record = {
            "chunk": self.n_chunks_,
            "n_samples": int(X.shape[0]),
            "n_samples_seen": self.n_samples_seen_,
            "scored": scored,
            "accuracy": pending["accuracy"],
            "cumulative_accuracy": self._accuracy.result() if self._accuracy.n_samples_seen else np.nan,
            "rolling_accuracy": self._rolling.result() if self._rolling.n_samples_seen else np.nan,
            "macro_f1": self._f1.result() if self._f1.n_samples_seen else np.nan,
            "fit_time_s": fit_time,
            "score_time_s": pending["score_time_s"],
            "memory_peak_bytes": peak,
            "retrained": after > before,
            "n_retrains": int(after),
            "buffered": int(getattr(est, "n_buffered_", 0)),
        }
        self.history.append(record)
        self.n_chunks_ += 1
        logger.info(
            "chunk %d | n=%d | acc=%.3f | cum_acc=%.3f | roll_acc=%.3f | fit=%.1f ms | retrained=%s",
            record["chunk"], record["n_samples"], record["accuracy"],
            record["cumulative_accuracy"], record["rolling_accuracy"],
            fit_time * 1e3, record["retrained"],
        )
        return record

    def process_chunk(self, X, y):
        """Test-then-train on one chunk: ``score_chunk`` then ``fit_chunk``.

        Returns
        -------
        dict : the log record (see ``fit_chunk``).
        """
        self.score_chunk(X, y)
        return self.fit_chunk(X, y)

    def run(self, stream):
        """Process every ``(X_chunk, y_chunk)`` pair of an iterable; returns ``self``."""
        for X, y in stream:
            self.process_chunk(X, y)
        return self

    # ------------------------------------------------------------- results
    def get_history(self):
        """The log as a dict of NumPy arrays, one entry per record key.

        Returns
        -------
        dict of str -> ndarray, each of shape ``(n_chunks,)``; empty dict if
        nothing has been logged. Convenient for plotting with ``visualise``.
        """
        if not self.history:
            return {}
        return {key: np.array([rec[key] for rec in self.history]) for key in self.history[0]}

    def summary(self):
        """Aggregate view of the run.

        Returns
        -------
        dict
            ``n_chunks``, ``n_samples``, ``n_retrains``, ``cumulative_accuracy``
            and ``rolling_accuracy`` (latest values, NaN before any scoring),
            ``total_fit_time_s`` and ``max_memory_peak_bytes``.
        """
        h = self.get_history()
        if not h:
            return {"n_chunks": 0, "n_samples": 0, "n_retrains": 0,
                    "cumulative_accuracy": np.nan, "rolling_accuracy": np.nan,
                    "total_fit_time_s": 0.0, "max_memory_peak_bytes": np.nan}
        peaks = h["memory_peak_bytes"]
        return {
            "n_chunks": self.n_chunks_,
            "n_samples": self.n_samples_seen_,
            "n_retrains": int(h["n_retrains"][-1]),
            "cumulative_accuracy": float(h["cumulative_accuracy"][-1]),
            "rolling_accuracy": float(h["rolling_accuracy"][-1]),
            "total_fit_time_s": float(h["fit_time_s"].sum()),
            "max_memory_peak_bytes": float(np.nan if np.isnan(peaks).all() else np.nanmax(peaks)),
        }
