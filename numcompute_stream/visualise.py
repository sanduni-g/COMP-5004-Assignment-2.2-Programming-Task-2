"""Reusable matplotlib plots for streaming experiments.

Every function builds a figure, optionally saves it (``save_path``) and/or
displays it (``show``), and returns the ``matplotlib.figure.Figure`` so it
can be customised or closed. Functions only need arrays, so they work with
``StreamTrainer.get_history()``, hand-made lists or logs loaded from a file.

NaN values (for example the accuracy before a tree's first retrain) are drawn
as gaps instead of being dropped or raising.
"""

import numpy as np

__all__ = [
    "plot_metric_over_time",
    "compare_models",
    "plot_predictions_vs_ground_truth",
]


def _pyplot():
    import matplotlib.pyplot as plt  # imported lazily so importing the package stays light
    return plt


def _as_series(values, name):
    """Return ``values`` as a non-empty 1-D float array."""
    try:
        a = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be numeric: {exc}") from exc
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1-D (one value per chunk), got shape {a.shape}")
    if a.size == 0:
        raise ValueError(f"{name} must not be empty")
    return a


def _finish(fig, save_path, show, dpi):
    """Apply layout, then save and/or show the figure."""
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    if show:
        _pyplot().show()
    return fig


def plot_metric_over_time(metric_values, title="Metric over time", ylabel="Metric",
                          xlabel="Chunk", save_path=None, show=False, ax=None,
                          rolling_window=None, dpi=150):
    """Plot a metric (e.g. accuracy) across chunks.

    Parameters
    ----------
    metric_values : array_like, shape (n_chunks,)
        One value per chunk; NaN entries become gaps.
    title, ylabel, xlabel : str
    save_path : str or path-like, optional
        Write the figure to this file (format from the extension).
    show : bool, default False
        Call ``plt.show()``. Leave False in notebooks, where the returned
        figure is displayed inline, and in tests.
    ax : matplotlib Axes, optional
        Draw on an existing axes instead of a new figure.
    rolling_window : int, optional
        Also draw a moving average (NaN-aware) of this many chunks.
    dpi : int, default 150

    Returns
    -------
    matplotlib.figure.Figure

    Shapes
    ------
    ``metric_values`` is ``(n_chunks,)``.

    Raises
    ------
    TypeError : non-numeric values.
    ValueError : values not 1-D or empty, or ``rolling_window`` < 1.
    """
    values = _as_series(metric_values, "metric_values")
    if rolling_window is not None and (not isinstance(rolling_window, (int, np.integer))
                                       or rolling_window < 1):
        raise ValueError(f"rolling_window must be a positive int, got {rolling_window!r}")
    plt = _pyplot()
    fig, ax = (plt.subplots(figsize=(7, 4)) if ax is None else (ax.figure, ax))
    x = np.arange(values.size)
    ax.plot(x, values, marker="o", markersize=3, linewidth=1.2, label=ylabel)
    if rolling_window is not None and rolling_window > 1:
        ok = ~np.isnan(values)
        num = np.convolve(np.where(ok, values, 0.0), np.ones(rolling_window), mode="full")[:values.size]
        den = np.convolve(ok.astype(float), np.ones(rolling_window), mode="full")[:values.size]
        smooth = np.divide(num, den, out=np.full(values.size, np.nan), where=den > 0)
        ax.plot(x, smooth, linewidth=2.2, label=f"{rolling_window}-chunk average")
        ax.legend()
    ax.set_xlim(-0.5, values.size - 0.5)  # keep leading NaN chunks visible as a gap
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    return _finish(fig, save_path, show, dpi)


def compare_models(metric1, metric2, labels=("Model 1", "Model 2"),
                   title="Model comparison", ylabel="Metric", xlabel="Chunk",
                   save_path=None, show=False, dpi=150):
    """Compare two models on a streaming metric (e.g. different ``buffer_size``).

    Parameters
    ----------
    metric1, metric2 : array_like, shape (n_chunks,)
        Metric per chunk for each model. Lengths may differ; the shorter
        curve simply ends earlier.
    labels : sequence of 2 str
        Legend names.
    title, ylabel, xlabel : str
    save_path, show, dpi :
        As in ``plot_metric_over_time``.

    Returns
    -------
    matplotlib.figure.Figure
        Top panel: both curves. Bottom panel: their difference
        ``metric1 - metric2`` over the shared chunks (NaN where either is
        missing), so it is clear when each model is ahead.

    Raises
    ------
    TypeError : non-numeric values.
    ValueError : inputs not 1-D or empty, or ``labels`` is not two strings.
    """
    m1 = _as_series(metric1, "metric1")
    m2 = _as_series(metric2, "metric2")
    if len(labels) != 2 or not all(isinstance(s, str) for s in labels):
        raise ValueError(f"labels must be a pair of strings, got {labels!r}")
    plt = _pyplot()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 6), sharex=True,
                                      gridspec_kw={"height_ratios": [3, 1.3]})
    top.plot(np.arange(m1.size), m1, marker="o", markersize=3, label=labels[0])
    top.plot(np.arange(m2.size), m2, marker="s", markersize=3, label=labels[1])
    top.set_ylabel(ylabel)
    top.set_title(title)
    top.legend()
    top.grid(alpha=0.3)
    n = m1.size if m1.size < m2.size else m2.size
    diff = m1[:n] - m2[:n]
    bottom.axhline(0.0, color="grey", linewidth=1)
    bottom.bar(np.arange(n), np.nan_to_num(diff), color=np.where(diff >= 0, "tab:blue", "tab:orange"))
    bottom.set_ylabel(f"{labels[0]} - {labels[1]}", fontsize=8)
    bottom.set_xlabel(xlabel)
    bottom.grid(alpha=0.3)
    return _finish(fig, save_path, show, dpi)


def plot_predictions_vs_ground_truth(y_true, y_pred, title="Predictions vs ground truth",
                                     max_points=300, save_path=None, show=False, dpi=150):
    """Visualise predictions against the actual labels of the latest chunk.

    Parameters
    ----------
    y_true, y_pred : array_like, shape (n_samples,)
        Class labels (numbers or strings).
    title : str
    max_points : int, default 300
        Show only the last ``max_points`` samples to keep the plot readable.
    save_path, show, dpi :
        As in ``plot_metric_over_time``.

    Returns
    -------
    matplotlib.figure.Figure
        Left: truth (line) and predictions (markers; wrong ones in red) per
        sample. Right: confusion counts as a heat map. The accuracy on the
        plotted samples is shown in the title.

    Raises
    ------
    ValueError : inputs not 1-D, empty, of different length, or ``max_points`` < 1.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError(f"Expected 1-D arrays, got shapes {y_true.shape} and {y_pred.shape}")
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true and y_pred must have the same shape, got {y_true.shape} and {y_pred.shape}")
    if y_true.size == 0:
        raise ValueError("y_true and y_pred must not be empty")
    if not isinstance(max_points, (int, np.integer)) or max_points < 1:
        raise ValueError(f"max_points must be a positive int, got {max_points!r}")
    y_true, y_pred = y_true[-max_points:], y_pred[-max_points:]

    classes = np.unique(np.concatenate([y_true, y_pred]))
    t_idx = np.searchsorted(classes, y_true)
    p_idx = np.searchsorted(classes, y_pred)
    wrong = t_idx != p_idx
    acc = 1.0 - wrong.mean()

    plt = _pyplot()
    fig, (ax, ax_cm) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [2.2, 1]})
    x = np.arange(y_true.size)
    ax.step(x, t_idx, where="mid", color="tab:blue", linewidth=1.2, label="ground truth")
    ax.scatter(x[~wrong], p_idx[~wrong], s=14, color="tab:green", label="correct prediction", zorder=3)
    ax.scatter(x[wrong], p_idx[wrong], s=26, color="red", marker="x", label="wrong prediction", zorder=4)
    ax.set_yticks(np.arange(classes.size))
    ax.set_yticklabels([str(c) for c in classes])
    ax.set_xlabel("Sample (latest chunk)")
    ax.set_ylabel("Class")
    ax.set_title(f"{title} (accuracy {acc:.1%})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8, frameon=False)
    ax.grid(alpha=0.3)

    cm = np.zeros((classes.size, classes.size), dtype=int)
    np.add.at(cm, (t_idx, p_idx), 1)
    ax_cm.imshow(cm, cmap="Blues")
    for i in range(classes.size):
        for j in range(classes.size):
            ax_cm.text(j, i, str(cm[i, j]), ha="center", va="center",
                       color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax_cm.set_xticks(np.arange(classes.size))
    ax_cm.set_yticks(np.arange(classes.size))
    ax_cm.set_xticklabels([str(c) for c in classes], rotation=45, ha="right")
    ax_cm.set_yticklabels([str(c) for c in classes])
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    ax_cm.set_title("Confusion counts")
    return _finish(fig, save_path, show, dpi)
