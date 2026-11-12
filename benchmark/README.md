# Benchmarks

Two benchmarks for the streaming decision tree. Run both from the repository root
(after `pip install -e ".[dev]"`):

```bash
python benchmark/bench_loop_vs_vectorised.py   # (a) loop vs vectorised
python benchmark/bench_buffer_size.py          # (b) buffer_size sweep
```

Each script prints a table and writes a CSV and a PNG to [`results/`](results). Data come
from a fixed seed, every comparison first checks that both implementations return the same
result, and timings are the fastest of several rounds.

## (a) Loop-based vs vectorised

Reference loop implementations (`loop_best_split`, `loop_predict`) live in
`numcompute_stream.benchmarking` and do the same work with plain Python lists and loops.

| Case | Vectorised (ms) | Python loop (ms) | Speedup |
|---|---:|---:|---:|
| best split, n=100 | 0.106 | 1.852 | 17x |
| best split, n=200 | 0.142 | 6.688 | 47x |
| best split, n=400 | 0.215 | 24.623 | 114x |
| best split, n=800 | 0.399 | 99.047 | 248x |
| predict, n=1,000 | 0.278 | 1.126 | 4x |
| predict, n=10,000 | 1.061 | 11.007 | 10x |
| predict, n=100,000 | 8.621 | 111.095 | 13x |

The split search gains more as `n` grows. The loop version is O(n) per candidate threshold,
so O(n²) per feature, whereas the vectorised version sorts once and uses cumulative class
counts, O(n log n). Prediction speed-up is smaller because tree routing is already linear
in `n` for both; vectorisation only removes per-sample interpreter overhead.

Environment: Python 3.15.1, NumPy 2.5.4, macOS (Apple silicon, arm64), 15 CPU cores.

![loop vs vectorised](results/loop_vs_vectorised.png)

## (b) Effect of `buffer_size`

A 12,000-sample stream with gradual concept drift (the class boundary rotates by 180°) is
processed in chunks of 50 with test-then-train, `max_depth=6`.

| buffer_size | Prequential accuracy | Retrains | Total fit (s) | Per retrain (ms) |
|---:|---:|---:|---:|---:|
| 50 | 0.845 | 240 | 0.161 | 0.67 |
| 100 | 0.859 | 120 | 0.135 | 1.12 |
| 250 | 0.874 | 48 | 0.110 | 2.27 |
| 500 | **0.879** | 24 | 0.089 | 3.70 |
| 1000 | 0.861 | 12 | 0.071 | 5.90 |
| 2000 | 0.795 | 6 | 0.059 | 9.72 |
| 4000 | 0.671 | 3 | 0.049 | 16.01 |

Findings:

- **Accuracy is a trade-off.** Very small buffers train each tree on too little data. Very
  large buffers train on plenty of data, but the tree is stale by the time it is replaced and
  the buffer spans several drift regimes. The best accuracy here is at `buffer_size` 250-500.
- **Training cost.** Each retrain gets more expensive as the buffer grows (roughly n log n),
  but there are fewer retrains, so total training time falls as `buffer_size` rises.
- **Practical rule.** Pick the largest buffer that still reacts to drift within an acceptable
  delay.

![buffer size](results/buffer_size.png)

Absolute timings vary by machine; the trends are what matter. Re-run the scripts to
regenerate the tables.
