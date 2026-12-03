"""
Download monthly 1-minute spot klines from Binance Vision (https://data.binance.vision).

Each monthly zip is downloaded, verified against its published .CHECKSUM (sha256), extracted to
data/raw/klines_1m/<SYMBOL>/<SYMBOL>-1m-<YYYY>-<MM>.csv, and the zip is deleted. Existing CSVs are skipped,
so the script is safe to interrupt and rerun. A manifest (data/raw/klines_1m/manifest.csv) records the
status and size of every month. Months Binance never published (a coin before it was listed) show as "missing".

CSV columns (no header): open_time, open, high, low, close, volume, close_time, quote_volume,
trade_count, taker_buy_base_volume, taker_buy_quote_volume, ignore. Timestamps are milliseconds.
"""

import hashlib
import shutil
import time
import zipfile

import pandas as pd
import requests

from src import config

BASE_URL = "https://data.binance.vision/data/spot/monthly/klines"
INTERVAL = "1m"
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT"]
START_MONTH = (2018, 1)
END_MONTH = (2023, 10)
MAX_ATTEMPTS = 3
RETRY_DELAY_SECONDS = 5
REQUEST_DELAY_SECONDS = 0.5


def month_range(start_month, end_month):
    year, month = start_month
    months = []
    while (year, month) <= end_month:
        months.append((year, month))
        month += 1
        if month > 12:
            year, month = year + 1, 1
    return months


def build_url(symbol, year, month):
    return f"{BASE_URL}/{symbol}/{INTERVAL}/{symbol}-{INTERVAL}-{year}-{month:02d}.zip"


def fetch_expected_checksum(zip_url):
    response = requests.get(zip_url + ".CHECKSUM", timeout=30)
    if response.status_code != 200:
        return None
    return response.text.split()[0].lower()


def sha256_of_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_month(symbol, year, month, out_dir):
    """Returns (status, size_bytes, error). status: ok | skipped | missing | failed."""
    csv_path = out_dir / symbol / f"{symbol}-{INTERVAL}-{year}-{month:02d}.csv"
    if csv_path.exists():
        return "skipped", csv_path.stat().st_size, ""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    zip_path = csv_path.with_suffix(".zip.part")
    url = build_url(symbol, year, month)
    last_error = ""

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = requests.get(url, stream=True, timeout=60)
            if response.status_code == 404:
                return "missing", 0, "not published"
            response.raise_for_status()
            with open(zip_path, "wb") as file_handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    file_handle.write(chunk)

            expected_hash = fetch_expected_checksum(url)
            if expected_hash is not None and sha256_of_file(zip_path) != expected_hash:
                raise ValueError("checksum mismatch")

            with zipfile.ZipFile(zip_path) as archive:
                with archive.open(archive.namelist()[0]) as source, open(csv_path, "wb") as target:
                    shutil.copyfileobj(source, target)
            zip_path.unlink()
            return "ok", csv_path.stat().st_size, ""
        except Exception as error:
            last_error = f"{type(error).__name__}: {error}"
            csv_path.unlink(missing_ok=True)
            zip_path.unlink(missing_ok=True)
            time.sleep(RETRY_DELAY_SECONDS * attempt)
    return "failed", 0, last_error


def main():
    out_dir = config.RAW_DIR / "klines_1m"
    out_dir.mkdir(parents=True, exist_ok=True)
    months = month_range(START_MONTH, END_MONTH)
    rows = []
    for symbol in SYMBOLS:
        for year, month in months:
            status, size_bytes, error = download_month(symbol, year, month, out_dir)
            rows.append({"symbol": symbol, "year": year, "month": month, "status": status,
                         "size_bytes": size_bytes, "error": error})
            if status != "skipped":
                print(f"{symbol} {year}-{month:02d}: {status} {error}")
            if status == "ok":
                time.sleep(REQUEST_DELAY_SECONDS)

    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_dir / "manifest.csv", index=False)
    print("\nStatus counts:", manifest["status"].value_counts().to_dict())
    print("Raw CSV size per symbol (GB):")
    print((manifest.groupby("symbol")["size_bytes"].sum() / 1e9).round(3).to_string())
    print(f"TOTAL raw size: {manifest['size_bytes'].sum() / 1e9:.2f} GB (rubric minimum: 1 GB)")
    failed = manifest[manifest["status"] == "failed"]
    if len(failed) > 0:
        print(f"\n{len(failed)} month(s) failed - rerun the script to retry them:")
        print(failed[["symbol", "year", "month", "error"]].to_string(index=False))


if __name__ == "__main__":
    main()