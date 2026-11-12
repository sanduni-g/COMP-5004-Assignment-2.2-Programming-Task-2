# NumCompute-Stream

A modular, decision tree-based **streaming machine learning framework** built from scratch on NumPy and matplotlib (no scikit-learn or pandas). It extends the NumCompute toolkit from Assignment 2.1 with incremental (`partial_fit` / `update`) versions of every component, a buffered decision tree, a stream trainer, and built-in plots.

## Overview

NumCompute-Stream is a library, not an application: you import the modules and call them from Python.

- `io` and `preprocessing` load CSV data and prepare it (scaling, imputing, encoding), with `partial_fit` for streams.
- `tree` holds `DecisionTreeClassifier` (Gini or entropy, vectorised split search) with **buffered retraining**: `partial_fit` collects chunks and rebuilds the tree once `buffer_size` samples have arrived; between retrains `predict` uses the latest tree.
- `stream` provides `StreamTrainer` (test-then-train loop with per-chunk logging) and `stream_chunks` (turns a dataset into a stream).
- `visualise` draws metric-over-time, model-comparison and predictions-vs-truth plots.
- `metrics` and `stats` have streaming counterparts (`update` / `result` / `reset`, rolling windows, `update_stats`).
- `pipeline` chains transformers and a model with `Pipeline.partial_fit`.
- `sort_search`, `rank`, `optim`, `utils` and `benchmarking` are shared building blocks and the loop-vs-vectorised timing harness.

Preprocessing steps follow `fit` / `transform` / `partial_fit` and models follow `fit` / `partial_fit` / `predict`. This lets `Pipeline` run them in order, passing each step's output to the next.

## Installation

Needs Python 3.10 or later, NumPy and matplotlib. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install .
```

Modules are used through their namespace, for example `from numcompute_stream import stats`, then `stats.mean(X)`.

### Development setup

```bash
pip install -e ".[dev]"
pytest
```

Runtime dependencies are NumPy and matplotlib; `pytest` is the only development dependency. To run the demo notebook also install `pip install -e ".[demo]"`.

## Streaming quick start

```python
from numcompute_stream import io
from numcompute_stream.pipeline import Pipeline
from numcompute_stream.preprocessing import SimpleImputer, StandardScaler
from numcompute_stream.stream import StreamTrainer, stream_chunks
from numcompute_stream.tree import DecisionTreeClassifier
from numcompute_stream.visualise import plot_metric_over_time

X, text = io.load_mixed_csv("demo/data/penguins.csv", [2, 3, 4, 5], [0, 1, 6], skip_header=1)
y = text[:, 0]                                            # species

pipe = Pipeline([("impute", SimpleImputer("median")),
                 ("scale", StandardScaler()),
                 ("model", DecisionTreeClassifier(max_depth=5, buffer_size=100))])

trainer = StreamTrainer(pipe)
for X_chunk, y_chunk in stream_chunks(X, y, chunk_size=25, shuffle=True, seed=0):
    trainer.process_chunk(X_chunk, y_chunk)               # score first, then partial_fit

print(trainer.summary())                                   # cumulative accuracy, retrains, timing, memory
plot_metric_over_time(trainer.get_history()["cumulative_accuracy"], ylabel="Accuracy",
                      save_path="accuracy.png")
```

Without the trainer, use the components directly:

```python
tree = DecisionTreeClassifier(max_depth=5, buffer_size=500)
for X_chunk, y_chunk in stream:
    tree.partial_fit(X_chunk, y_chunk)      # retrains once 500 samples are buffered, then clears the buffer
tree.predict(X_new)                         # always uses the most recently trained tree
```

The full walkthrough, with logs and plots, is [`demo/stream_demo.ipynb`](demo/stream_demo.ipynb).

## Examples (batch API)

The examples use the Palmer Penguins file in `demo/data/penguins.csv` and are run from the repository root. The earlier walkthrough is in [`demo/quickstart.ipynb`](demo/quickstart.ipynb).

### Load, clean and prepare data

```python
import numpy as np
from numcompute_stream import io
from numcompute_stream.pipeline import Pipeline
from numcompute_stream.preprocessing import OneHotEncoder, SimpleImputer, StandardScaler

# Numeric columns become floats (blank fields are NaN), text columns stay strings.
X_num, X_cat = io.load_mixed_csv("demo/data/penguins.csv", numeric_cols=[2, 3, 4, 5],
                                 categorical_cols=[0, 1, 6], skip_header=1)
# X_num.shape == (344, 4), with 8 missing values

pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                 ("scale", StandardScaler())])
Z = pipe.fit_transform(X_num)            # (344, 4), each column mean 0, std 1

X_cat = np.where(X_cat == "", "unknown", X_cat)
H = OneHotEncoder().fit_transform(X_cat) # (344, 9): one 0/1 column per category
```

### Statistics

```python
from numcompute_stream import stats

stats.mean(X_num, axis=0)                     # [nan nan nan nan]  NaN propagates by default
stats.mean(X_num, axis=0, nan_policy="omit")  # [43.92 17.15 200.92 4201.75]
stats.quantile(X_num, [0.25, 0.5, 0.75], axis=0, nan_policy="omit").shape  # (3, 4)
counts, edges = stats.histogram(X_num[:, 2], bins=5)  # NaN is dropped; 6 edges
```

### Sorting, searching and ranking

```python
from numcompute_stream import rank, sort_search

v = np.array([3.0, 9.0, 1.0, 9.0, 4.0])
sort_search.topk(v, 2)                          # (array([9., 9.]), array([3, 1]))
sort_search.quickselect(v, 2, seed=0)           # 4.0, the 3rd smallest
sort_search.binary_search([1, 3, 3, 7], [3, 5]) # (array([1, 3]), array([ True, False]))

rank.rank(v, "average")   # [2.  4.5 1.  4.5 3. ]  tied values share the mean rank
rank.rank(v, "dense")     # [2 4 1 4 3]
rank.rank(v, "ordinal")   # [2 4 1 5 3]
rank.percentile(v, [25, 50], interpolation="midpoint")  # [3. 4.]
```

### Metrics, gradients and stable functions

```python
from numcompute_stream import metrics, optim, utils

metrics.accuracy([0, 1, 1, 0], [0, 1, 0, 0])          # 0.75
metrics.confusion_matrix([0, 1, 1, 0], [0, 1, 0, 0])  # [[2 0]
                                                      #  [1 1]]

optim.grad(lambda x: x[0] ** 2 + 3 * x[1], np.array([1.0, 2.0]))  # [2. 3.]
optim.jacobian(lambda x: np.array([x[0] * x[1], x[0] + x[1]]),
               np.array([1.0, 2.0]))                               # [[2. 1.]
                                                                   #  [1. 1.]]

utils.softmax(np.array([1000.0, 1001.0, 1002.0]))  # [0.09 0.24 0.67], no overflow
```

## API overview

| Module | Public API |
|---|---|
| `io` | `load_csv`, `iter_csv_chunks`, `read_header`, `split_columns`, `load_mixed_csv`, `DEFAULT_MISSING` |
| `preprocessing` | `StandardScaler`, `MinMaxScaler`, `SimpleImputer` (alias `Imputer`), `OneHotEncoder`: `fit`, `partial_fit`, `transform`, `fit_transform` (scalers also `inverse_transform`), `NotFittedError` |
| `sort_search` | `stable_sort`, `multi_key_sort`, `topk`, `quickselect`, `binary_search` |
| `rank` | `rank` (`average`, `dense`, `ordinal`), `percentile` (`linear`, `lower`, `higher`, `midpoint`) |
| `stats` | `mean`, `median`, `var`, `std`, `min`, `max`, `quantile`, `histogram`; streaming: `RunningStats` (`update` / `update_stats`), `StreamingQuantile`, `StreamingHistogram` |
| `metrics` | `accuracy`, `precision`, `recall`, `f1`, `confusion_matrix`, `mse`, `roc_curve`, `auc`; streaming (`update`, `result`, `reset`, optional `window`): `StreamingAccuracy`, `StreamingPrecision`, `StreamingRecall`, `StreamingF1`, `StreamingConfusionMatrix`, `StreamingAUC` |
| `tree` | `DecisionTreeClassifier` (`fit`, `partial_fit`, `predict`, `predict_proba`, `score`; `criterion`, `max_depth`, `min_samples_split`, `max_features`, `buffer_size`), `NotFittedError` |
| `stream` | `StreamTrainer` (`process_chunk`, `score_chunk`, `fit_chunk`, `run`, `get_history`, `summary`), `stream_chunks` |
| `visualise` | `plot_metric_over_time`, `compare_models`, `plot_predictions_vs_ground_truth` (all accept `save_path` and `show`) |
| `optim` | `grad`, `jacobian` (`central` or `forward`), `line_search` |
| `pipeline` | `Transformer`, `Estimator`, `Pipeline`, `FeatureUnion` (both with `partial_fit`) |
| `utils` | `as_float_array`, `logsumexp`, `log_softmax`, `softmax`, `sigmoid`, `relu`, `pairwise_diff`, `euclidean_distance`, `manhattan_distance`, `batch_iter` |
| `benchmarking` | `time_function`, `compare`, `environment_info`, `format_table`, `loop_best_split`, `loop_predict`, `run_all`, `run_size_sweep` |

Conventions shared across the package:

- **Shapes:** 2-D data is `(n_samples, n_features)`. Every docstring lists parameters, return values, shapes, exceptions and time/space complexity.
- **Axis:** `axis=None` returns a scalar, `axis=0` one value per column `(n_features,)` and `axis=1` one value per row `(n_samples,)`.
- **NaN:** `stats` functions take `nan_policy="propagate" | "omit" | "raise"`. `topk`, `quickselect`, `rank` and `percentile` raise a `ValueError` on NaN because NaN has no defined order; `stable_sort` and `multi_key_sort` place NaN last. Streaming scalers and imputers skip NaN per feature, and the tree imputes NaN with the training median.
- **Errors:** `ValueError` for invalid values or shapes and `TypeError` for wrong types, with a message stating what was expected and what was received. Calling `transform` before `fit` raises `NotFittedError`, a subclass of `ValueError`; predicting with a tree that has not yet been trained raises `tree.NotFittedError`.
- **Streaming:** every streaming class takes chunks with `partial_fit` (models, transformers) or `update` / `update_stats` (metrics, statistics); empty chunks are ignored and a change of feature count raises `ValueError`.

## Design notes

- **Buffered retraining.** `DecisionTreeClassifier.partial_fit` appends each chunk to a buffer; when it holds at least `buffer_size` samples the tree is rebuilt on the buffered data only and the buffer is cleared. `predict` keeps using the last tree in between. A small buffer adapts quickly to drift but trains on little data; a large one is more stable but slower to adapt (see the benchmark).
- **Vectorised split search.** Each feature column is sorted once, cumulative class counts give the class counts left and right of every threshold, and the weighted impurity of all thresholds is evaluated in one NumPy pass. Thresholds are midpoints between distinct values; gain ties go to the lowest feature index, then the lowest threshold, so results are deterministic.
- **Numerical stability.** Running mean/variance use Welford/Chan merging (stable for large offsets); zero-variance features keep scale 1; NaN-only features and empty chunks are handled; entropy avoids `0 * log 0`; MSE and distances promote or rescale to avoid integer and floating-point overflow.
- **Streaming statistics.** Mean and variance are exact; quantiles are exact in a sliding window or via reservoir sampling beyond `max_samples`; the streaming AUC accumulates score histograms; rolling metrics (`window=N`) use the last N samples.

## Testing

```bash
pytest                                  # all tests
pytest tests/test_tree.py tests/test_stream.py -v
pytest --cov=numcompute_stream --cov-report=term-missing   # needs pytest-cov
```

The suite has more than 350 tests covering the batch API and the streaming behaviour (buffer filling and retraining, chunk-versus-batch equivalence, NaN and zero-variance chunks, new classes appearing mid-stream, rolling windows, input validation and plotting with a non-interactive backend).

## Project layout

```
numcompute_stream/   package (tree, stream, visualise, preprocessing, stats, metrics, pipeline, io, ...)
tests/               unit tests (pytest)
demo/                stream_demo.ipynb (streaming demo), quickstart.ipynb, data/penguins.csv
benchmark/           loop-vs-vectorised and buffer_size benchmarks, results/
```

## Performance

`numcompute_stream.benchmarking` times each vectorised function against a plain Python loop that computes the same result with the same time complexity, so the difference comes from vectorisation. Both results are checked to agree before timing, inputs come from a fixed seed, and each time is the fastest of several rounds.

**Streaming benchmarks** (see [`benchmark/README.md`](benchmark/README.md) for tables and plots):

```bash
python benchmark/bench_loop_vs_vectorised.py   # tree split search 17x-248x and predict 4x-13x faster vectorised
python benchmark/bench_buffer_size.py          # accuracy and retrain time versus buffer_size
```

On a drifting stream, prequential accuracy peaks at `buffer_size` 250-500 (0.874-0.879) and falls to 0.671 at 4000, while total training time keeps falling as the buffer grows.

**Batch library benchmarks.**
The table below is the output of the benchmark section in [`demo/quickstart.ipynb`](demo/quickstart.ipynb) (`run_all(repeat=3)`). The same benchmarks can also be run from a terminal, which additionally shows how the speedup grows with input size:

```bash
python -m numcompute_stream.benchmarking
```

Environment: Python 3.15.1, NumPy 2.5.4, macOS 26.5.1 (Apple silicon, arm64), 15 CPU cores.

| Benchmark | Vectorised (ms) | Python loop (ms) | Speedup |
|---|---:|---:|---:|
| stats.mean, (2000, 50), axis=0 | 0.024 | 1.561 | 64x |
| stats.var, (2000, 50), axis=0 | 0.090 | 4.260 | 47x |
| rank.rank (average), 5000 values | 0.177 | 3.203 | 18x |
| sort_search.binary_search, 10000 queries in 1000000 values | 0.223 | 8.572 | 38x |
| metrics.confusion_matrix, 100000 samples, 5 classes | 0.841 | 1.913 | 2x |
| utils.euclidean_distance, (200, 10) vs (200, 10) | 0.472 | 11.477 | 24x |
| utils.softmax, (2000, 10), axis=1 | 0.122 | 1.048 | 9x |

Times depend on the machine and its load, so absolute numbers will differ; the speedups are the comparable result.

## AI acknowledgement

Generative AI assistant was used for:

- breaking the assignment down into tasks and planning the work and commits.
- brainstorming design and test cases.
- discuss and explore the structure of some modules and their corresponding tests.
- generating the NumPy-style docstring format used in the code comments.
