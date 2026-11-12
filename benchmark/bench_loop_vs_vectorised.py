"""Benchmark (a): loop-based vs vectorised decision tree operations.

Run from the repository root::

    python benchmark/bench_loop_vs_vectorised.py

Writes ``benchmark/results/loop_vs_vectorised.csv`` and ``.png``. For every
case the two implementations are first checked to give the same result (via
``benchmarking.compare``), then timed (fastest of several rounds, fixed seed).
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from numcompute_stream.benchmarking import (
    compare,
    environment_info,
    loop_best_split,
    loop_predict,
)
from numcompute_stream.tree import DecisionTreeClassifier, _impurity

RESULTS = Path(__file__).parent / "results"
SEED = 0


def make_data(n, n_features=4, seed=SEED):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features))
    y = ((X[:, 0] + X[:, 1] * X[:, 2] + 0.3 * rng.normal(size=n)) > 0).astype(int)
    return X, y


def bench_split_search(sizes, repeat=3):
    rows = []
    for n in sizes:
        X, y = make_data(n)
        X_list, y_list = X.tolist(), y.tolist()
        tree = DecisionTreeClassifier()
        tree.classes_ = np.array([0, 1])
        parent = float(_impurity(np.bincount(y).astype(float), "gini"))

        def vectorised():
            j, thr, gain = tree._best_split(X, y, parent)
            return np.array([j, thr, gain])

        def loop():
            return np.array(loop_best_split(X_list, y_list, 2, "gini"))

        rows.append({**compare(f"best split, n={n}", vectorised, loop, repeat=repeat), "n": n,
                     "operation": "split search"})
    return rows


def bench_predict(sizes, repeat=3):
    rows = []
    X_train, y_train = make_data(2000)
    tree = DecisionTreeClassifier(max_depth=8).fit(X_train, y_train)
    for n in sizes:
        X, _ = make_data(n, seed=1)
        rows.append({**compare(f"predict, n={n}", lambda: tree.predict(X),
                               lambda: loop_predict(tree, X), repeat=repeat),
                     "n": n, "operation": "predict"})
    return rows


def save(rows):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "loop_vs_vectorised.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["operation", "n", "vectorised_ms", "loop_ms", "speedup"])
        for r in rows:
            writer.writerow([r["operation"], r["n"], f"{r['vectorised'] * 1e3:.4f}",
                             f"{r['loop'] * 1e3:.4f}", f"{r['speedup']:.1f}"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, op in zip(axes, ("split search", "predict")):
        sub = [r for r in rows if r["operation"] == op]
        ns = [r["n"] for r in sub]
        ax.plot(ns, [r["loop"] * 1e3 for r in sub], "o-", label="Python loop")
        ax.plot(ns, [r["vectorised"] * 1e3 for r in sub], "s-", label="vectorised")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("samples")
        ax.set_ylabel("time (ms)")
        ax.set_title(op)
        ax.grid(alpha=0.3, which="both")
        ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "loop_vs_vectorised.png", dpi=150)
    plt.close(fig)


def main():
    rows = bench_split_search([100, 200, 400, 800]) + bench_predict([1_000, 10_000, 100_000])
    print("Environment:", ", ".join(f"{k}={v}" for k, v in environment_info().items()))
    print(f"{'case':<24}{'vectorised ms':>15}{'loop ms':>12}{'speedup':>10}")
    for r in rows:
        print(f"{r['name']:<24}{r['vectorised'] * 1e3:>15.3f}{r['loop'] * 1e3:>12.3f}{r['speedup']:>9.0f}x")
    save(rows)
    print(f"Saved results to {RESULTS}")


if __name__ == "__main__":
    main()
