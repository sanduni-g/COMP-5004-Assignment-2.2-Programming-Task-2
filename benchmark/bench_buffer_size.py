"""Benchmark (b): effect of ``buffer_size`` on streaming accuracy and retraining time.

Run from the repository root::

    python benchmark/bench_buffer_size.py

A synthetic stream with *gradual concept drift* is processed with the
test-then-train protocol (``StreamTrainer``) for several buffer sizes. The
tree is retrained from scratch on the buffered samples only, so a small buffer
adapts quickly but sees little data and retrains often, while a large buffer
sees more data per tree but reacts to drift late. Writes
``benchmark/results/buffer_size.csv`` and ``.png``.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from numcompute_stream.benchmarking import environment_info
from numcompute_stream.stream import StreamTrainer, stream_chunks
from numcompute_stream.tree import DecisionTreeClassifier

RESULTS = Path(__file__).parent / "results"
SEED = 0
N_SAMPLES = 12_000
CHUNK_SIZE = 50
BUFFER_SIZES = [50, 100, 250, 500, 1000, 2000, 4000]


def make_drifting_stream(n=N_SAMPLES, n_features=4, seed=SEED):
    """Two noisy classes whose separating direction rotates slowly over time."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features))
    angle = np.linspace(0.0, np.pi, n)  # decision boundary rotates by 180 degrees
    score = np.cos(angle) * X[:, 0] + np.sin(angle) * X[:, 1] + 0.25 * rng.normal(size=n)
    return X, (score > 0).astype(int)


def run_one(buffer_size, X, y, max_depth=6):
    trainer = StreamTrainer(DecisionTreeClassifier(max_depth=max_depth, buffer_size=buffer_size),
                            rolling_window=1000, track_memory=False)
    trainer.run(stream_chunks(X, y, CHUNK_SIZE))
    h = trainer.get_history()
    retrain_times = h["fit_time_s"][h["retrained"]]
    return {
        "buffer_size": buffer_size,
        "accuracy": float(h["cumulative_accuracy"][-1]),
        "n_retrains": int(h["n_retrains"][-1]),
        "total_fit_s": float(h["fit_time_s"].sum()),
        "mean_retrain_ms": float(retrain_times.mean() * 1e3) if retrain_times.size else float("nan"),
        "curve": h["rolling_accuracy"],
    }


def save(rows):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "buffer_size.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["buffer_size", "prequential_accuracy", "n_retrains",
                         "total_fit_s", "mean_retrain_ms"])
        for r in rows:
            writer.writerow([r["buffer_size"], f"{r['accuracy']:.4f}", r["n_retrains"],
                             f"{r['total_fit_s']:.4f}", f"{r['mean_retrain_ms']:.3f}"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    sizes = [r["buffer_size"] for r in rows]
    axes[0].plot(sizes, [r["accuracy"] for r in rows], "o-")
    axes[0].set_ylabel("prequential accuracy")
    axes[1].plot(sizes, [r["total_fit_s"] for r in rows], "o-", color="tab:orange", label="total")
    axes[1].plot(sizes, [r["mean_retrain_ms"] / 1e3 for r in rows], "s--", color="tab:red",
                 label="per retrain")
    axes[1].set_ylabel("training time (s)")
    axes[1].set_yscale("log")
    axes[1].legend()
    for ax in axes[:2]:
        ax.set_xscale("log")
        ax.set_xlabel("buffer_size")
        ax.grid(alpha=0.3, which="both")
    for r in rows:
        axes[2].plot(r["curve"], label=f"buffer={r['buffer_size']}")
    axes[2].set_xlabel("chunk")
    axes[2].set_ylabel("rolling accuracy (last 1000)")
    axes[2].legend(fontsize=7, ncol=2)
    axes[2].grid(alpha=0.3)
    fig.suptitle("Effect of buffer_size on a drifting stream")
    fig.tight_layout()
    fig.savefig(RESULTS / "buffer_size.png", dpi=150)
    plt.close(fig)


def main():
    X, y = make_drifting_stream()
    print("Environment:", ", ".join(f"{k}={v}" for k, v in environment_info().items()))
    print(f"{'buffer':>8}{'accuracy':>10}{'retrains':>10}{'total fit s':>13}{'ms/retrain':>12}")
    rows = []
    for size in BUFFER_SIZES:
        r = run_one(size, X, y)
        rows.append(r)
        print(f"{r['buffer_size']:>8}{r['accuracy']:>10.3f}{r['n_retrains']:>10}"
              f"{r['total_fit_s']:>13.3f}{r['mean_retrain_ms']:>12.2f}")
    save(rows)
    print(f"Saved results to {RESULTS}")


if __name__ == "__main__":
    main()
