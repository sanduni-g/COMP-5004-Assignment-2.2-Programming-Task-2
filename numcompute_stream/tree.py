"""Decision tree classifier with buffered streaming retraining.

``DecisionTreeClassifier.fit`` grows a CART-style tree from scratch using Gini
or entropy impurity. ``partial_fit`` supports streams: each chunk is appended
to an internal buffer and, once the buffer holds at least ``buffer_size``
samples, the tree is retrained on the buffered data and the buffer is cleared.
Between retrains ``predict`` keeps using the most recently trained tree.
"""

import warnings

import numpy as np

_MIN_GAIN = 1e-12


class NotFittedError(RuntimeError):
    """Raised when predicting before the tree has been trained."""


def _impurity(counts, criterion):
    """Impurity of class-count rows.

    Parameters
    ----------
    counts : ndarray of shape (..., n_classes)
    criterion : {"gini", "entropy"}

    Returns
    -------
    ndarray of shape (...). Rows with zero total give impurity 0.
    """
    total = counts.sum(axis=-1, keepdims=True)
    p = counts / np.maximum(total, 1)
    if criterion == "gini":
        return (total[..., 0] > 0) * (1.0 - np.sum(p * p, axis=-1))
    safe = np.where(p > 0, p, 1.0)  # log(1) = 0 avoids 0 * log(0)
    return -np.sum(p * np.log2(safe), axis=-1)


class _Node:
    """Internal tree node; a leaf has ``feature is None``."""

    __slots__ = ("feature", "threshold", "left", "right", "counts")

    def __init__(self, counts):
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None
        self.counts = counts


class DecisionTreeClassifier:
    """Depth-limited decision tree classifier with buffered streaming updates.

    Parameters
    ----------
    criterion : {"gini", "entropy"}, default "gini"
    max_depth : int or None, default None
        Maximum depth (root has depth 0). ``None`` grows until pure.
    min_samples_split : int, default 2
        Minimum samples a node needs to be considered for splitting.
    max_features : int, float, {"sqrt", "log2"} or None, default None
        Features examined per split. A float is a fraction of all features.
    buffer_size : int, default 500
        Number of buffered samples that triggers retraining in ``partial_fit``.
    random_state : int or None
        Seed for feature subsampling when ``max_features`` is set.

    Shapes
    ------
    ``X`` is ``(n_samples, n_features)``, ``y`` is ``(n_samples,)``,
    ``predict`` returns ``(n_samples,)`` and ``predict_proba`` returns
    ``(n_samples, n_classes)`` with columns ordered as ``classes_``.

    Notes
    -----
    NaNs in ``X`` are replaced by the per-feature median seen at training
    time, both in training and prediction. Split thresholds are midpoints
    between distinct sorted values; ties in gain go to the lowest feature
    index and then the lowest threshold, so results are deterministic.
    Zero-gain splits are accepted (needed for XOR-like data) because every
    split puts samples on both sides, so growth always terminates.
    Each split search is O(n_features * n log n) and fully vectorised over
    candidate thresholds.
    """

    def __init__(self, criterion="gini", max_depth=None, min_samples_split=2,
                 max_features=None, buffer_size=500, random_state=None):
        if criterion not in ("gini", "entropy"):
            raise ValueError(f"criterion must be 'gini' or 'entropy', got {criterion!r}")
        if max_depth is not None and (not isinstance(max_depth, (int, np.integer)) or max_depth < 0):
            raise ValueError(f"max_depth must be a non-negative int or None, got {max_depth!r}")
        if not isinstance(min_samples_split, (int, np.integer)) or min_samples_split < 2:
            raise ValueError(f"min_samples_split must be an int >= 2, got {min_samples_split!r}")
        if not isinstance(buffer_size, (int, np.integer)) or buffer_size < 1:
            raise ValueError(f"buffer_size must be a positive int, got {buffer_size!r}")
        self._validate_max_features(max_features)
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.max_features = max_features
        self.buffer_size = int(buffer_size)
        self.random_state = random_state
        self.root_ = None
        self.classes_ = None
        self.n_features_in_ = None
        self.n_retrains_ = 0
        self._buf_X = []
        self._buf_y = []

    # ------------------------------------------------------------------ checks
    @staticmethod
    def _validate_max_features(mf):
        if mf is None or mf in ("sqrt", "log2"):
            return
        if isinstance(mf, bool):
            raise ValueError(f"Invalid max_features: {mf!r}")
        if isinstance(mf, (int, np.integer)) and mf >= 1:
            return
        if isinstance(mf, float) and 0.0 < mf <= 1.0:
            return
        raise ValueError(
            f"max_features must be None, 'sqrt', 'log2', an int >= 1 or a float in (0, 1], got {mf!r}"
        )

    @staticmethod
    def _check_X(X):
        try:
            X = np.asarray(X, dtype=float)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"X must be numeric: {exc}") from exc
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D (n_samples, n_features), got shape {X.shape}")
        if X.shape[1] == 0:
            raise ValueError("X must have at least one feature")
        if np.isinf(X).any():
            raise ValueError("X contains infinite values")
        return X

    @staticmethod
    def _check_y(y, n):
        y = np.asarray(y)
        if y.ndim != 1:
            raise ValueError(f"y must be 1-D (n_samples,), got shape {y.shape}")
        if y.shape[0] != n:
            raise ValueError(f"X and y have inconsistent lengths: {n} vs {y.shape[0]}")
        return y

    def _check_fitted(self):
        if self.root_ is None:
            raise NotFittedError(
                "Tree has not been trained yet; call fit, or partial_fit until "
                f"buffer_size={self.buffer_size} samples have been collected"
            )

    # --------------------------------------------------------------- training
    def fit(self, X, y):
        """Train the tree from scratch on ``(X, y)`` and return ``self``.

        Any buffered streaming data is discarded.
        """
        X = self._check_X(X)
        y = self._check_y(y, X.shape[0])
        if X.shape[0] == 0:
            raise ValueError("Cannot fit on an empty dataset")
        if np.issubdtype(y.dtype, np.floating) and np.isnan(y).any():
            raise ValueError("y contains NaN")

        self._buf_X, self._buf_y = [], []
        self.n_features_in_ = X.shape[1]
        self.classes_, y_idx = np.unique(y, return_inverse=True)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns
            fill = np.nanmedian(X, axis=0)
        self._fill = np.where(np.isnan(fill), 0.0, fill)
        X = np.where(np.isnan(X), self._fill, X)

        self._rng = np.random.default_rng(self.random_state)
        self.root_ = self._grow(X, y_idx, depth=0)
        return self

    def partial_fit(self, X_chunk, y_chunk):
        """Append a chunk to the buffer; retrain once it holds ``buffer_size`` samples.

        Returns ``self``. Predictions use the last trained tree until the
        next retrain; the buffer is cleared after each retrain.
        """
        X = self._check_X(X_chunk)
        y = self._check_y(y_chunk, X.shape[0])
        if X.shape[0] == 0:
            return self
        expected = self.n_features_in_
        if self._buf_X:
            expected = self._buf_X[0].shape[1]
        if expected is not None and X.shape[1] != expected:
            raise ValueError(f"X has {X.shape[1]} features, expected {expected}")

        self._buf_X.append(X)
        self._buf_y.append(y)
        if self.n_buffered_ >= self.buffer_size:
            Xb = np.concatenate(self._buf_X)
            yb = np.concatenate(self._buf_y)
            self.fit(Xb, yb)
            self.n_retrains_ += 1
        return self

    @property
    def n_buffered_(self):
        """Number of samples currently waiting in the buffer."""
        return int(sum(len(b) for b in self._buf_y))

    def _n_candidate_features(self, n_features):
        mf = self.max_features
        if mf is None:
            return n_features
        if mf == "sqrt":
            k = int(np.sqrt(n_features))
        elif mf == "log2":
            k = int(np.log2(n_features))
        elif isinstance(mf, float):
            k = int(mf * n_features)
        else:
            k = int(mf)
        return int(min(n_features, max(1, k)))

    def _best_split(self, X, y_idx, parent_impurity):
        """Return ``(feature, threshold, gain)`` of the best split or ``None``.

        For each feature the column is sorted once, cumulative class counts
        give the left/right counts for every candidate threshold, and the
        weighted impurity of all thresholds is computed in one vectorised pass.
        """
        n, n_features = X.shape
        k = len(self.classes_)
        onehot = np.eye(k)[y_idx]
        n_try = self._n_candidate_features(n_features)
        if n_try < n_features:
            features = np.sort(self._rng.choice(n_features, size=n_try, replace=False))
        else:
            features = range(n_features)

        total = onehot.sum(axis=0)
        left_n = np.arange(1, n)
        best = None
        for j in features:
            order = np.argsort(X[:, j], kind="stable")
            xs = X[order, j]
            valid = xs[:-1] < xs[1:]
            if not valid.any():
                continue
            left = np.cumsum(onehot[order], axis=0)[:-1]
            right = total - left
            weighted = (left_n * _impurity(left, self.criterion)
                        + (n - left_n) * _impurity(right, self.criterion)) / n
            weighted = np.where(valid, weighted, np.inf)
            i = int(np.argmin(weighted))  # first minimum -> lowest threshold
            gain = parent_impurity - weighted[i]
            if gain >= -_MIN_GAIN and (best is None or gain > best[2] + _MIN_GAIN):
                best = (int(j), 0.5 * (xs[i] + xs[i + 1]), float(gain))
        return best

    def _grow(self, X, y_idx, depth):
        counts = np.bincount(y_idx, minlength=len(self.classes_)).astype(float)
        node = _Node(counts)
        n = len(y_idx)
        if (n < self.min_samples_split
                or (self.max_depth is not None and depth >= self.max_depth)
                or np.count_nonzero(counts) == 1):
            return node
        split = self._best_split(X, y_idx, float(_impurity(counts, self.criterion)))
        if split is None:
            return node
        feature, threshold, _ = split
        go_left = X[:, feature] <= threshold
        node.feature, node.threshold = feature, threshold
        node.left = self._grow(X[go_left], y_idx[go_left], depth + 1)
        node.right = self._grow(X[~go_left], y_idx[~go_left], depth + 1)
        return node

    # ------------------------------------------------------------- prediction
    def _leaf_counts(self, X):
        """Route every row to its leaf; returns ``(n_samples, n_classes)`` counts."""
        out = np.empty((X.shape[0], len(self.classes_)))
        stack = [(self.root_, np.arange(X.shape[0]))]
        while stack:
            node, idx = stack.pop()
            if idx.size == 0:
                continue
            if node.feature is None:
                out[idx] = node.counts
                continue
            go_left = X[idx, node.feature] <= node.threshold
            stack.append((node.left, idx[go_left]))
            stack.append((node.right, idx[~go_left]))
        return out

    def _prepare_predict(self, X):
        self._check_fitted()
        X = self._check_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        return np.where(np.isnan(X), self._fill, X)

    def predict_proba(self, X):
        """Class probabilities, shape ``(n_samples, n_classes)``."""
        counts = self._leaf_counts(self._prepare_predict(X))
        return counts / counts.sum(axis=1, keepdims=True)

    def predict(self, X):
        """Predicted labels, shape ``(n_samples,)``. Ties pick the lowest class."""
        counts = self._leaf_counts(self._prepare_predict(X))
        return self.classes_[np.argmax(counts, axis=1)]

    def score(self, X, y):
        """Mean accuracy of ``predict(X)`` against ``y``."""
        y = self._check_y(y, np.asarray(X).shape[0])
        return float(np.mean(self.predict(X) == y)) if len(y) else float("nan")

    def get_depth(self):
        """Depth of the trained tree (a single leaf has depth 0)."""
        self._check_fitted()

        def depth(node):
            return 0 if node.feature is None else 1 + max(depth(node.left), depth(node.right))

        return depth(self.root_)

    def get_n_nodes(self):
        """Total number of nodes in the trained tree."""
        self._check_fitted()

        def count(node):
            return 1 if node.feature is None else 1 + count(node.left) + count(node.right)

        return count(self.root_)
