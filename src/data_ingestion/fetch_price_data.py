import re
import pandas as pd
from src import config


def _find_file_for_coin(coin: str):
    """
    Find the raw CSV for a given coin symbol (e.g. "BTC") by matching the
    Binance_<SYMBOL>USDT_1h... naming pattern.
    """
    pattern = re.compile(rf"Binance_{coin}USDT_1h.*\.csv$", re.IGNORECASE)
    matches = [p for p in config.RAW_PRICE_DIR.glob("*.csv") if pattern.match(p.name)]
    if not matches:
        return None
    return matches[0]


def load_raw_price_data(coins=None) -> pd.DataFrame:
    """
    Load and concatenate the per-coin CSVs for the given coins (defaults to
    config.COINS). Adds a standardized `coin` column and renames the
    per-coin `Volume <COIN>` column to a generic `volume_base`.
    """
    coins = coins or config.COINS
    frames = []

    for coin in coins:
        path = _find_file_for_coin(coin)
        if path is None:
            raise FileNotFoundError(
                f"No raw CSV found for {coin} in {config.RAW_PRICE_DIR} "
                f"(expected something like 'Binance_{coin}USDT_1h.csv')"
            )
        df = pd.read_csv(path)

        # The per-coin volume column is named "Volume <COIN>", e.g. "Volume BTC"
        volume_base_col = f"Volume {coin}"
        if volume_base_col not in df.columns:
            raise ValueError(
                f"Expected column '{volume_base_col}' not found in {path.name}; "
                f"got columns: {df.columns.tolist()}"
            )

        df = df.rename(
            columns={
                "Date": "date",
                "Symbol": "symbol",
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                volume_base_col: "volume_base",
                "Volume USDT": "volume_usdt",
                "tradecount": "trade_count",
            }
        )
        df["coin"] = coin
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    return combined


def filter_to_study_coins(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize timestamps, sort ascending by time,
    and restrict to config.START_DATE/END_DATE.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], utc=True, format="mixed")
    df = df.sort_values(["coin", "date"]).reset_index(drop=True)

    start = pd.Timestamp(config.START_DATE, tz="UTC")
    end = pd.Timestamp(config.END_DATE, tz="UTC")
    df = df[(df["date"] >= start) & (df["date"] <= end)]

    keep_cols = ["date", "coin", "open", "high", "low", "close", "volume_base", "volume_usdt", "trade_count"]
    return df[keep_cols].reset_index(drop=True)


def save_interim(df: pd.DataFrame, filename: str = "price_filtered.parquet") -> None:
    """Write the cleaned price data to data/interim/."""
    config.ensure_data_dirs_exist()
    out_path = config.INTERIM_DIR / filename
    df.to_parquet(out_path, index=False)


if __name__ == "__main__":
    raw = load_raw_price_data()
    filtered = filter_to_study_coins(raw)
    save_interim(filtered)
    print(f"Saved {len(filtered)} rows across {filtered['coin'].nunique()} coins.")
    print(filtered.head())
