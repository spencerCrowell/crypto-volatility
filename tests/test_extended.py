"""Unit tests for event_study_extended helpers (run with: pytest)."""

import numpy as np
import pandas as pd

from src.analysis.event_study_extended import _prefix, _wmean, add_isolation_flags, build_daily_series


def test_wmean_averages_window_and_enforces_coverage():
    arr = np.array([1.0, 2.0, 3.0, 4.0])
    csum, ccnt = _prefix(arr)
    assert _wmean(csum, ccnt, 4, np.array([2]), -2, 2)[0] == 2.5       # mean of all four

    sparse = np.array([np.nan, np.nan, 3.0, 4.0])                       # only 2 of 4 present (< 75% coverage)
    csum, ccnt = _prefix(sparse)
    assert np.isnan(_wmean(csum, ccnt, 4, np.array([2]), -2, 2)[0])


def test_isolation_flags_mark_only_events_without_close_neighbours():
    ev = pd.DataFrame({"hour_idx": [0, 10, 500]})   # first two are 10h apart, third is far from both
    out = add_isolation_flags(ev)
    assert out["iso_hourly"].tolist() == [False, False, True]
    assert out["iso_daily"].tolist() == [False, False, True]


def test_daily_series_requires_minimum_hours():
    arr = np.full(48, np.nan)
    arr[:17] = 1.0     # day 0: 17 candles -> below the 18-candle minimum
    arr[24:42] = 2.0   # day 1: 18 candles -> kept
    daily = build_daily_series({"BTC": (0, arr)})
    start, vals = daily["BTC"]
    assert start == 0
    assert np.isnan(vals[0])
    assert vals[1] == 2.0


def test_common_keeps_only_events_valid_under_every_scheme():
    from src.analysis.event_study_extended import _common

    df = pd.DataFrame({
        "event_id": [1, 1, 2, 2, 3],
        "metric": ["m"] * 5,
        "scheme": ["placebo_global", "placebo_local", "placebo_global", "placebo_local", "placebo_global"],
        "excess_pooled": [1.0, 2.0, np.nan, 3.0, 4.0],
    })
    out = _common(df, ["event_id", "metric"], "excess_pooled")
    assert sorted(out["event_id"].unique()) == [1]   # event 2 lacks a global value, event 3 lacks a local one