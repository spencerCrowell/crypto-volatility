"""
Central configuration: file paths, date ranges, coin list, and API keys.

Import from here rather than hardcoding paths/params in individual scripts,
so scope changes (e.g. adding a coin, narrowing the date range) only need
to happen in one place.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_PRICE_DIR = RAW_DIR / "price"
RAW_EVENTS_DIR = RAW_DIR / "events"
RAW_MACRO_DIR = RAW_DIR / "macro"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
RESULTS_DIR = OUTPUTS_DIR / "results"

RAW_KLINES_DIR = RAW_DIR / "klines_1m"
PARQUET_DIR = DATA_DIR / "parquet"
KLINES_PARQUET_DIR = PARQUET_DIR / "klines_1m"

# ---------------------------------------------------------------------------
# Study scope
# ---------------------------------------------------------------------------
# Ticker symbols to keep from the 34-coin Kaggle dataset. Start small
# (BTC, ETH + a couple of liquid altcoins) and expand later if time allows.
COINS = ["BTC", "ETH", "SOL", "ADA"]

# Overall date range for the study. Adjust to match what the price dataset
# actually covers once you've inspected it.
START_DATE = "2018-01-01"
END_DATE = "2023-10-01"

# Rolling window sizes (in hours) used for realized-volatility calculations
# around each event timestamp.
VOLATILITY_WINDOWS_HOURS = [1, 4]

# GDELT query terms per event category. Each list is OR'd together, then
# AND'd against GDELT_CONTEXT_TERMS (also OR'd) to keep results crypto-relevant.
# Tune these after an initial pull — especially the influencer bucket, which
# tends to be noisiest.
GDELT_CONTEXT_TERMS = ["crypto", "cryptocurrency", "bitcoin"]

GDELT_CATEGORY_TERMS = {
    "regulatory": ["SEC", "regulation", "ban", "lawsuit"],
    "security_hack": ["hack", "exploit", "breach", "stolen"],
    "influencer": ["tweet", "musk", "influencer"],
}

GDELT_REQUEST_DELAY_SECONDS = 12
GDELT_RETRY_DELAY_SECONDS = 30  # base delay; retries back off further (see fetch_gdelt_events.py)
GDELT_MAX_RETRIES = 3

# Size of each date chunk queried (GDELT caps num_records at 250 per request,
# so smaller chunks reduce truncation risk for busy periods).
GDELT_CHUNK_DAYS = 30

# ---------------------------------------------------------------------------
# API keys / secrets (loaded from .env — see .env.example)
# ---------------------------------------------------------------------------
FRED_API_KEY = os.getenv("FRED_API_KEY")

# Event study
EVENT_TOP_QUANTILE = 0.90
SENSITIVITY_QUANTILES = [0.75]   # also re-runs with a looser event definition
EVENT_MIN_DAILY_ARTICLES = 5
EVENT_MIN_SEPARATION_HOURS = 24
BASELINE_WINDOW_HOURS = (-72, -24)
EVENT_WINDOW_HOURS = (-6, 6)
PROFILE_HOURS = (-24, 48)
WINDOW_MIN_COVERAGE = 0.75
PLACEBO_DRAWS_PER_EVENT = 20
PLACEBO_EXCLUSION_HOURS = 48
BOOTSTRAP_RESAMPLES = 2000
RANDOM_SEED = 42
USE_SPARK = False
EVENT_TIME_METHOD = "peak_hour"   # or "first_article" to reproduce the old behavior

def ensure_data_dirs_exist() -> None:
    """Create the data/output directory tree if it doesn't already exist."""
    for d in [
        RAW_PRICE_DIR,
        RAW_EVENTS_DIR,
        RAW_MACRO_DIR,
        INTERIM_DIR,
        PROCESSED_DIR,
        FIGURES_DIR,
        RESULTS_DIR,
        RAW_KLINES_DIR,
        PARQUET_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)
