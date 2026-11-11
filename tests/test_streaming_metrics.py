"""Streaming metrics: update / result / reset, accumulation and rolling windows."""

import numpy as np
import pytest

from numcompute_stream import metrics as m


def feed(metric, y_true, y_other, size):
    for i in range(0, len(y_true), size):
        metric.update(y_true[i:i + size], y_other[i:i + size])
    return metric


def test_accuracy_hand_computed_across_chunks():
    acc = m.StreamingAccuracy()
    acc.update([1, 0, 1], [1, 1, 1]).update([0, 0], [0, 1])
    assert acc.result() == pytest.approx(3 / 5)
    assert acc.n_samples_seen == 5


def test_result_before_update_raises_and_reset_clears():
    acc = m.StreamingAccuracy()
    with pytest.raises(ValueError, match="No samples"):
        acc.result()
    acc.update([1], [1])
    acc.reset()
    assert acc.n_samples_seen == 0
    with pytest.raises(ValueError):
        acc.result()


def test_update_validates_shapes_and_ignores_empty_chunks():
    acc = m.StreamingAccuracy()
    with pytest.raises(ValueError, match="1-D"):
        acc.update([[1]], [[1]])
    with pytest.raises(ValueError, match="Expected shape"):
        acc.update([1, 0], [1])
    acc.update([], [])
    assert acc.n_samples_seen == 0


@pytest.mark.parametrize("cls,fn", [
    (m.StreamingPrecision, m.precision),
    (m.StreamingRecall, m.recall),
    (m.StreamingF1, m.f1),
])
@pytest.mark.parametrize("average", ["binary", "macro"])
def test_streaming_prf_matches_batch(cls, fn, average):
    rng = np.random.default_rng(4)
    y = rng.integers(0, 3, 200)
    p = np.where(rng.random(200) < 0.6, y, rng.integers(0, 3, 200))
    streamed = feed(cls(average=average), y, p, 23).result()
    assert streamed == pytest.approx(fn(y, p, average=average))


def test_precision_recall_f1_hand_values():
    y_true = [1, 1, 1, 0, 0, 0]
    y_pred = [1, 1, 0, 1, 0, 0]
    # tp=2, fp=1, fn=1 -> precision = recall = f1 = 2/3
    for cls in (m.StreamingPrecision, m.StreamingRecall, m.StreamingF1):
        assert feed(cls(), y_true, y_pred, 2).result() == pytest.approx(2 / 3)


def test_micro_and_weighted_averages():
    y_true = [0, 0, 0, 1]
    y_pred = [0, 0, 1, 1]
    # recall per class: 2/3 and 1; micro = accuracy = 3/4; weighted = (3*2/3 + 1*1)/4
    assert m.StreamingRecall(average="micro").update(y_true, y_pred).result() == pytest.approx(0.75)
    assert m.StreamingRecall(average="weighted").update(y_true, y_pred).result() == pytest.approx(0.75)


def test_zero_division_and_unseen_positive_label_give_zero():
    p = m.StreamingPrecision().update([0, 0], [0, 0])
    assert p.result() == 0.0
    assert m.StreamingRecall(pos_label=9).update([0, 1], [0, 1]).result() == 0.0


def test_invalid_average_and_window():
    with pytest.raises(ValueError, match="average"):
        m.StreamingF1(average="samples")
    with pytest.raises(ValueError, match="window"):
        m.StreamingAccuracy(window=0)


def test_confusion_matrix_accumulates_and_grows_with_new_class():
    cm = m.StreamingConfusionMatrix()
    cm.update([0, 1], [0, 0])
    labels, mat = cm.result()
    np.testing.assert_array_equal(mat, [[1, 0], [1, 0]])
    cm.update([2, 0], [2, 1])
    labels, mat = cm.result()
    assert list(labels) == [0, 1, 2]
    np.testing.assert_array_equal(mat, [[1, 1, 0], [1, 0, 0], [0, 0, 1]])


def test_confusion_matrix_string_labels_and_match_batch():
    y = np.array(["a", "b", "a", "c", "b", "a"])
    p = np.array(["a", "a", "a", "c", "b", "b"])
    labels, mat = feed(m.StreamingConfusionMatrix(), y, p, 2).result()
    np.testing.assert_array_equal(mat, m.confusion_matrix(y, p))
    assert list(labels) == ["a", "b", "c"]


def test_rolling_window_accuracy_uses_latest_samples_only():
    acc = m.StreamingAccuracy(window=3)
    acc.update([1, 1, 1, 1], [0, 0, 0, 0])  # all wrong
    acc.update([1, 1], [1, 1])  # window is now: wrong, right, right
    assert acc.result() == pytest.approx(2 / 3)
    assert acc.n_samples_seen == 3


def test_rolling_window_confusion_and_string_labels():
    cm = m.StreamingConfusionMatrix(window=2)
    cm.update(["x", "y", "y"], ["x", "x", "y"])
    labels, mat = cm.result()
    assert list(labels) == ["x", "y"]
    np.testing.assert_array_equal(mat, [[0, 0], [1, 1]])


def test_cumulative_differs_from_windowed_after_drift():
    cumulative, rolling = m.StreamingAccuracy(), m.StreamingAccuracy(window=4)
    for yt, yp in ([1, 1, 1, 1], [1, 1, 1, 1]), ([1, 1, 1, 1], [0, 0, 0, 0]):
        cumulative.update(yt, yp)
        rolling.update(yt, yp)
    assert cumulative.result() == 0.5 and rolling.result() == 0.0


def test_auc_perfect_and_random_hand_values():
    perfect = m.StreamingAUC().update([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert perfect.result() == pytest.approx(1.0)
    tied = m.StreamingAUC().update([0, 1], [0.5, 0.5])
    assert tied.result() == pytest.approx(0.5)


def test_auc_accumulates_and_matches_exact_within_bin_width():
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 400)
    s = np.clip(0.3 * y + rng.random(400) * 0.7, 0, 1)
    streamed = feed(m.StreamingAUC(n_bins=2000), y, s, 50).result()
    fpr, tpr, _ = m.roc_curve(y, s)
    assert streamed == pytest.approx(m.auc(fpr, tpr), abs=2e-3)


def test_auc_window_is_exact_over_recent_samples():
    auc = m.StreamingAUC(window=4)
    auc.update([1, 1, 0, 0], [0.0, 0.1, 0.9, 1.0])  # inverted ranking: AUC 0
    auc.update([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])  # window now holds only this
    assert auc.result() == pytest.approx(1.0)


def test_auc_errors():
    a = m.StreamingAUC()
    a.update([1, 1], [0.2, 0.3])
    with pytest.raises(ValueError, match="positive and negative"):
        a.result()
    with pytest.raises(ValueError, match="NaN"):
        a.update([0], [np.nan])
    with pytest.raises(ValueError, match="n_bins"):
        m.StreamingAUC(n_bins=0)
    with pytest.raises(ValueError, match="score_range"):
        m.StreamingAUC(score_range=(1, 0))


def test_auc_scores_outside_range_are_clipped_not_dropped():
    a = m.StreamingAUC().update([0, 1], [-5.0, 7.0])
    assert a.result() == pytest.approx(1.0)
    assert a.n_samples_seen == 2
