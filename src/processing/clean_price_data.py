"""
Clean and standardize the filtered price data: fix timestamp formats,
handle missing hours, standardize timezone to UTC.
"""

import pandas as pd

from src import config


def standardize_timestamps(df: pd.DataFrame, timestamp_col: str = "date") -> pd.DataFrame:
    """Parse and standardize timestamps to UTC."""
    df[timestamp_col] = pd.to_datetime(df[timestamp_col], utc=True)
    return df


def flag_missing_hours(df: pd.DataFrame, timestamp_col: str = "date") -> pd.DataFrame:
    """
    Identify gaps in the hourly time series per coin, so you know how much
    imputation (if any) is needed before computing rolling volatility.
    """
    raise NotImplementedError


def save_cleaned(df: pd.DataFrame, filename: str = "price_clean.parquet") -> None:
    config.ensure_data_dirs_exist()
    out_path = config.INTERIM_DIR / filename
    df.to_parquet(out_path, index=False)


if __name__ == "__main__":
    df = pd.read_parquet(config.INTERIM_DIR / "price_filtered.parquet")
    df = standardize_timestamps(df)
    save_cleaned(df)
