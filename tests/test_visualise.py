"""Tests for numcompute_stream.visualise (rendered with the Agg backend)."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from numcompute_stream.visualise import (
    compare_models,
    plot_metric_over_time,
    plot_predictions_vs_ground_truth,
)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_metric_plot_returns_figure_with_labels_and_data():
    fig = plot_metric_over_time([0.5, 0.7, 0.9], title="Acc", ylabel="Accuracy")
    assert isinstance(fig, Figure)
    ax = fig.axes[0]
    assert ax.get_title() == "Acc" and ax.get_ylabel() == "Accuracy"
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), [0.5, 0.7, 0.9])


def test_metric_plot_keeps_nan_as_gap():
    fig = plot_metric_over_time([np.nan, np.nan, 0.8, 0.9])
    y = fig.axes[0].lines[0].get_ydata()
    assert np.isnan(y[:2]).all() and y[2] == 0.8


def test_metric_plot_x_axis_covers_leading_nan_chunks():
    fig = plot_metric_over_time([np.nan, np.nan, 0.8, 0.9])
    assert fig.axes[0].get_xlim() == (-0.5, 3.5)


def test_metric_plot_rolling_average_values():
    fig = plot_metric_over_time([1.0, 3.0, 5.0], rolling_window=2)
    smooth = fig.axes[0].lines[1].get_ydata()
    np.testing.assert_allclose(smooth, [1.0, 2.0, 4.0])


def test_metric_plot_rolling_average_skips_nan():
    fig = plot_metric_over_time([np.nan, 2.0, 4.0], rolling_window=2)
    np.testing.assert_allclose(fig.axes[0].lines[1].get_ydata(), [np.nan, 2.0, 3.0])


def test_metric_plot_saves_png(tmp_path):
    path = tmp_path / "acc.png"
    plot_metric_over_time([0.1, 0.2], save_path=path)
    assert path.exists() and path.stat().st_size > 0
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_metric_plot_draws_on_given_axes():
    fig, ax = plt.subplots()
    out = plot_metric_over_time([1, 2, 3], ax=ax)
    assert out is fig and len(ax.lines) == 1


def test_show_calls_pyplot_show(monkeypatch):
    calls = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: calls.append(1))
    plot_metric_over_time([1, 2], show=True)
    plot_metric_over_time([1, 2], show=False)
    assert calls == [1]


@pytest.mark.parametrize("bad,exc", [
    ([], ValueError), ([[1, 2], [3, 4]], ValueError), (["a", "b"], TypeError),
])
def test_metric_plot_input_errors(bad, exc):
    with pytest.raises(exc):
        plot_metric_over_time(bad)


def test_metric_plot_bad_rolling_window():
    with pytest.raises(ValueError, match="rolling_window"):
        plot_metric_over_time([1, 2], rolling_window=0)


def test_compare_models_draws_both_curves_and_difference():
    fig = compare_models([0.5, 0.6, 0.7], [0.4, 0.8, 0.7], labels=("A", "B"))
    top, bottom = fig.axes
    assert [t.get_text() for t in top.get_legend().get_texts()] == ["A", "B"]
    heights = [p.get_height() for p in bottom.patches]
    np.testing.assert_allclose(heights, [0.1, -0.2, 0.0], atol=1e-12)


def test_compare_models_different_lengths_and_save(tmp_path):
    path = tmp_path / "cmp.png"
    fig = compare_models([0.1, 0.2, 0.3], [0.2], save_path=path)
    assert len(fig.axes[1].patches) == 1
    assert path.exists()


def test_compare_models_label_validation():
    with pytest.raises(ValueError, match="labels"):
        compare_models([1], [1], labels=("only one",))
    with pytest.raises(ValueError, match="labels"):
        compare_models([1], [1], labels=(1, 2))


def test_predictions_plot_counts_and_title_accuracy():
    fig = plot_predictions_vs_ground_truth([0, 1, 1, 0], [0, 1, 0, 0])
    ax, ax_cm = fig.axes
    assert "75.0%" in ax.get_title()
    texts = [t.get_text() for t in ax_cm.texts]
    assert texts == ["2", "0", "1", "1"]  # [[2, 0], [1, 1]] row by row


def test_predictions_plot_string_labels_and_unseen_predicted_class():
    fig = plot_predictions_vs_ground_truth(["a", "a", "b"], ["a", "c", "b"])
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["a", "b", "c"]


def test_predictions_plot_max_points_keeps_latest(tmp_path):
    y = np.arange(10) % 2
    fig = plot_predictions_vs_ground_truth(y, y, max_points=4, save_path=tmp_path / "p.png")
    assert len(fig.axes[0].lines[0].get_xdata()) == 4


def test_predictions_plot_errors():
    with pytest.raises(ValueError, match="same shape"):
        plot_predictions_vs_ground_truth([1, 2], [1])
    with pytest.raises(ValueError, match="1-D"):
        plot_predictions_vs_ground_truth([[1]], [[1]])
    with pytest.raises(ValueError, match="empty"):
        plot_predictions_vs_ground_truth([], [])
    with pytest.raises(ValueError, match="max_points"):
        plot_predictions_vs_ground_truth([1], [1], max_points=0)
