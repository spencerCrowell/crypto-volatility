"""
Clean the raw per-category GDELT pulls: dedupe articles, drop low-quality
sources, and combine into a single events table with a category column.

Since GDELT queries are already category-specific (see config.GDELT_QUERIES),
this step is mostly about quality filtering rather than tagging from scratch.
"""

import re
import pandas as pd

from src import config


def load_raw_events() -> pd.DataFrame:
    """Load and concatenate the per-category GDELT CSVs from data/raw/events/."""
    frames = []
    for category in config.GDELT_CATEGORY_TERMS:
        path = config.RAW_EVENTS_DIR / f"gdelt_{category}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found — run fetch_gdelt_events.py first."
            )
        frames.append(pd.read_csv(path))
    return pd.concat(frames, ignore_index=True)


def _normalize_title(title) -> str:
    return re.sub(r"[^a-z0-9 ]", "", str(title).lower()).strip()


def deduplicate_events(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse timestamps, then drop (a) repeated URLs within a category and
    (b) syndicated stories: same normalized title, same category, same day.
    An article matching several categories is deliberately kept in each.
    """
    df = df.copy()
    df["seendate"] = pd.to_datetime(df["seendate"], format="%Y%m%dT%H%M%SZ", utc=True)
    df = df.drop_duplicates(subset=["event_category", "url"])
    df["_title_key"] = df["title"].map(_normalize_title)
    df["_day"] = df["seendate"].dt.date
    df = df.drop_duplicates(subset=["event_category", "_title_key", "_day"])
    return df.drop(columns=["_title_key", "_day"]).reset_index(drop=True)


def filter_low_quality_sources(df: pd.DataFrame) -> pd.DataFrame:
    """Keep English articles with a non-empty title."""
    df = df[df["language"] == "English"]
    df = df[df["title"].notna() & (df["title"].str.strip() != "")]
    return df.reset_index(drop=True)


def save_events(df: pd.DataFrame, filename: str = "events_clean.parquet") -> None:
    config.ensure_data_dirs_exist()
    out_path = config.INTERIM_DIR / filename
    df.to_parquet(out_path, index=False)


if __name__ == "__main__":
    df = load_raw_events()
    df = deduplicate_events(df)
    df = filter_low_quality_sources(df)
    save_events(df)
