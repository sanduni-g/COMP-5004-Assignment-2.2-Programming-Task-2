"""Streaming statistics: RunningStats.update_stats, quantiles and histograms."""

import numpy as np
import pytest

from numcompute_stream.stats import RunningStats, StreamingHistogram, StreamingQuantile


def test_running_stats_update_stats_alias_matches_update():
    rs = RunningStats()
    assert rs.update_stats([1.0, 2.0]) is rs
    rs.update_stats([3.0, 4.0])
    assert rs.count == 4 and float(rs.mean) == 2.5 and float(rs.variance()) == 1.25


def test_quantile_exact_across_chunks():
    sq = StreamingQuantile()
    sq.update_stats([1.0, 2.0]).update_stats([3.0, 4.0])
    # 1,2,3,4: median 2.5, 25th percentile 1.75 by linear interpolation
    assert sq.median() == 2.5
    np.testing.assert_allclose(sq.quantile([0.25, 1.0]), [1.75, 4.0])


def test_quantile_sliding_window_keeps_latest_values():
    sq = StreamingQuantile(window=3)
    sq.update_stats([100.0, 200.0, 300.0]).update_stats([1.0, 2.0])
    # window holds 300, 1, 2
    assert sq.median() == 2.0
    assert sq.count == 5


def test_quantile_ignores_nan_and_empty_chunks():
    sq = StreamingQuantile().update_stats([np.nan, 2.0]).update_stats([])
    assert sq.count == 1 and sq.median() == 2.0


def test_quantile_cap_is_reproducible_and_bounded():
    data = np.arange(1000.0)
    a = StreamingQuantile(max_samples=100, seed=3)
    b = StreamingQuantile(max_samples=100, seed=3)
    for c in np.split(data, 10):
        a.update_stats(c)
        b.update_stats(c)
    assert a._values.size == 100
    assert a.median() == b.median()
    assert abs(a.median() - 499.5) < 100  # approximate but sensible


def test_quantile_errors():
    sq = StreamingQuantile()
    with pytest.raises(ValueError, match="No values"):
        sq.median()
    sq.update_stats([1.0])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        sq.quantile(1.5)
    with pytest.raises(ValueError, match="window"):
        StreamingQuantile(window=0)
    with pytest.raises(TypeError):
        sq.update_stats(["a"])
    sq.reset()
    assert sq.count == 0


def test_histogram_accumulates_counts_across_chunks():
    h = StreamingHistogram(bins=4, range=(0, 4))
    h.update_stats([0.5, 1.5]).update_stats([1.7, 3.0, 4.0])
    # bins [0,1) [1,2) [2,3) [3,4]; 3.0 and the right edge 4.0 land in the last bin
    np.testing.assert_array_equal(h.counts, [1, 2, 0, 2])


def test_histogram_under_and_overflow_and_nan():
    h = StreamingHistogram(bins=2, range=(0, 2))
    h.update_stats([-1.0, 0.5, 5.0, np.nan])
    assert h.underflow == 1 and h.overflow == 1
    np.testing.assert_array_equal(h.counts, [1, 0])


def test_histogram_sliding_window_drops_old_chunks():
    h = StreamingHistogram(bins=2, range=(0, 2), window=2)
    h.update_stats([0.5]).update_stats([1.5]).update_stats([1.6])
    np.testing.assert_array_equal(h.counts, [0, 2])


def test_histogram_density_integrates_to_one_and_empty_is_zero():
    h = StreamingHistogram(bins=4, range=(0, 2))
    assert h.density().sum() == 0
    h.update_stats([0.1, 0.6, 1.1, 1.9, 1.95])
    assert np.sum(h.density() * np.diff(h.edges)) == pytest.approx(1.0)


def test_histogram_validation_and_reset():
    with pytest.raises(ValueError, match="range"):
        StreamingHistogram(bins=3)
    with pytest.raises(ValueError, match="finite"):
        StreamingHistogram(bins=3, range=(0, np.inf))
    with pytest.raises(ValueError, match="bins"):
        StreamingHistogram(bins=0, range=(0, 1))
    h = StreamingHistogram(bins=2, range=(0, 2)).update_stats([0.5])
    h.reset()
    assert h.counts.sum() == 0
