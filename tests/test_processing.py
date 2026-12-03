"""Unit tests for the event-study helpers (run with: pytest)."""

import pandas as pd

from src.analysis.event_study import _day_type_key, _to_hour_idx, select_events


def test_day_type_key_separates_weekend_and_hour():
    sat = _to_hour_idx(pd.Timestamp("2023-01-07 14:00", tz="UTC"))  # Saturday
    mon = _to_hour_idx(pd.Timestamp("2023-01-09 14:00", tz="UTC"))  # Monday
    assert _day_type_key(sat) % 2 == 1  # weekend flag set
    assert _day_type_key(mon) % 2 == 0
    assert _day_type_key(sat) // 2 == 14
    assert _day_type_key(mon) // 2 == 14


def test_select_events_picks_the_high_article_day():
    base = pd.Timestamp("2022-03-01", tz="UTC")
    rows = []
    for d in range(30):  # quiet days: 3 articles each
        rows += [("regulatory", base + pd.Timedelta(days=d, hours=12 + i)) for i in range(3)]
    rows += [("regulatory", base + pd.Timedelta(days=10, hours=9, minutes=i)) for i in range(40)]  # big story
    events = pd.DataFrame(rows, columns=["event_category", "seendate"])

    ev = select_events(events, top_quantile=0.95)

    assert len(ev) == 1
    assert ev.loc[0, "event_time"] == base + pd.Timedelta(days=10, hours=9)  # first article of the day
    assert ev.loc[0, "intensity"] == 43


def test_event_time_is_peak_coverage_hour_not_first_article():
    base = pd.Timestamp("2022-03-01", tz="UTC")
    rows = []
    for d in range(30):  # quiet days
        rows += [("regulatory", base + pd.Timedelta(days=d, hours=12 + i)) for i in range(3)]
    rows += [("regulatory", base + pd.Timedelta(days=10, minutes=5))]  # stray early-morning article
    rows += [("regulatory", base + pd.Timedelta(days=10, hours=15, minutes=i)) for i in range(40)]  # real burst
    events = pd.DataFrame(rows, columns=["event_category", "seendate"])

    ev = select_events(events, top_quantile=0.95)

    assert len(ev) == 1
    assert ev.loc[0, "event_time"] == base + pd.Timedelta(days=10, hours=15)  # not 00:00