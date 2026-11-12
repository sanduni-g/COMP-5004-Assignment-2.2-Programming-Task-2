"""
NumCompute-Stream: a modular, decision tree-based streaming ML framework built on NumPy and matplotlib.

The public API is organised by submodule: use ``numcompute_stream.<module>``, e.g.
``from numcompute_stream import stats`` then ``stats.mean(X)``.
Names are not re-exported at the top level, which avoids clashes such as 
the ``rank`` module and the ``rank`` function.

Streaming pieces: ``tree`` (buffered decision tree), ``stream`` (``StreamTrainer``),
``visualise`` (plots) and the ``partial_fit`` / ``update`` APIs of ``preprocessing``,
``stats``, ``metrics`` and ``pipeline``.

``benchmarking`` is a development tool and is not imported here.
"""

from . import (
    io,
    metrics,
    optim,
    pipeline,
    preprocessing,
    rank,
    sort_search,
    stats,
    stream,
    tree,
    utils,
    visualise,
)

__version__ = "0.1.0"

__all__ = [
    "io",
    "metrics",
    "optim",
    "pipeline",
    "preprocessing",
    "rank",
    "sort_search",
    "stats",
    "stream",
    "tree",
    "utils",
    "visualise",
]
