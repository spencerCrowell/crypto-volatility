# Crypto-Specific Events and Volatility

COMP 644 (Big Data) final project, solo.

**Research question:** Are crypto-specific news events (regulatory, security/hack, influencer) associated with
volatility in BTC, ETH, SOL and ADA, and do event features improve next-day volatility forecasts?

## Architecture

```mermaid
flowchart LR
    subgraph SRC["Data sources"]
        A["Binance Vision<br/>1-minute klines<br/>BTC ETH SOL ADA"]
        B["GDELT DOC 2.0 API<br/>crypto news articles"]
    end
    subgraph ING["Ingestion"]
        C["download_binance_klines<br/>1.52 GB CSV, checksum-verified"]
        D["fetch_gdelt_events<br/>resumable, rate-limited"]
        E["categorize_events<br/>dedupe, quality filter<br/>40.7K articles"]
    end
    subgraph SPK["Spark batch jobs"]
        F["csv_to_parquet<br/>explicit schema<br/>10.7M rows, 0.61 GB"]
        G["build_features<br/>window functions, aggregation,<br/>event join"]
    end
    subgraph STORE["Parquet store"]
        H[("klines_1m<br/>by symbol, year")]
        I[("hourly_features")]
        J[("daily_features")]
    end
    subgraph STR["Structured Streaming"]
        K["replay: chunk files<br/>arrive over time"]
        L["stream_volatility<br/>1h event-time windows,<br/>watermark, spike flags"]
    end
    subgraph ML["MLlib"]
        M["train_mllib<br/>linear, random forest, GBT<br/>with / without event features"]
    end
    N["make_figures + report"]

    A --> C --> F --> H
    B --> D --> E
    H --> G
    E --> G
    G --> I
    G --> J
    H --> K --> L
    I -->|"stream-static join:<br/>spike thresholds"| L
    J --> M --> N
    L --> N
```

## Data

| Source | What | Size | Access |
|---|---|---|---|
| [Binance Vision](https://data.binance.vision) | Monthly 1-minute spot klines for BTCUSDT, ETHUSDT, SOLUSDT, ADAUSDT, 2018-01 to 2023-10 (246 monthly files; 34 months unpublished because SOL listed Aug 2020 and ADA Apr 2018) | 1.52 GB raw CSV, 10,719,800 rows; 0.61 GB as Parquet | Public, no key; files verified against Binance's published SHA-256 checksums |
| [GDELT DOC 2.0 API](https://www.gdeltproject.org/) | Crypto-related news articles in three categories (regulatory, security_hack, influencer), via the `gdeltdoc` library | 40.7K articles after deduplication and source filtering | Public, rate limited (about 1 request / 5 s) |
| Kaggle "Crypto Data Hourly Price Since 2017 To 2023-10" (legacy) | Hourly prices used for the first, pandas-based event study | small | Manual download |

### Parquet schema (`data/parquet/klines_1m`, partitioned by `symbol`, `year`)

| Column | Type | Meaning |
|---|---|---|
| open, high, low, close | double | candle prices (USDT) |
| volume | double | volume in base-coin units |
| quote_volume | double | volume in USDT |
| trade_count | long | number of trades |
| taker_buy_base_volume, taker_buy_quote_volume | double | taker-buy volumes |
| open_ts, close_ts | timestamp (UTC) | candle open and close time |
| coin | string | e.g. BTC |
| month | int | month of `open_ts` |
| symbol, year | string, int | partition columns |

Derived tables: `hourly_features` (hourly OHLCV, realized and Parkinson volatility) and `daily_features`
(one row per coin per day: volatility, volume, rolling means, GDELT counts by category, next-day target).

Minute gaps (candles missing between consecutive rows): BTC 8,065 minutes in 31 gaps (longest 2,010 min),
ETH 8,066, ADA 5,882, SOL 1,425. Days with under 18 hours of candles are dropped from the daily table.

## Setup

Requirements: Python 3.10+, Java 17+ (for Spark), about 5 GB free disk.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
```

## Run order

```bash
# prices (1 GB+)
python -m src.data_ingestion.download_binance_klines
python -m src.processing.csv_to_parquet

# events
python -m src.data_ingestion.fetch_gdelt_events        # slow: resumable, rate limited
python -m src.processing.categorize_events

# Spark jobs
python -m src.processing.build_features
python -m src.processing.stream_volatility             # Structured Streaming replay (FTX period)
python -m src.processing.train_mllib

# figures and stats
python -m src.analysis.make_figures

# earlier pandas event study (hourly data)
python -m src.analysis.event_study
python -m src.analysis.event_study_extended
```

Outputs land in `outputs/results/` (CSV and text) and `outputs/figures/` (PNG).

## Methods in brief

- **Volatility:** daily realized volatility from 1-minute log returns (returns are not computed across data
  gaps); Parkinson high-low estimator as a second measure.
- **Spark batch:** window functions (lag per coin for gaps and returns, lead and rolling windows for targets
  and features), hourly and daily aggregation, pivot and left join of daily GDELT counts.
- **Structured Streaming:** a replay thread drops 2-hour chunk files of 1-minute candles into a directory;
  Spark reads them as a stream, builds 1-hour event-time windows with a 10-minute watermark, and joins each
  window to a per-coin spike threshold (95th percentile of batch hourly volatility).
- **MLlib:** next-day log realized volatility. Chronological split (train to 2020, validation 2021,
  test 2022 to Oct 2023). Linear (ridge), random forest and GBT, each with and without event features, one
  shared hyperparameter setting per model so the comparison is controlled; paired block bootstrap for the
  event effect.

## Results (from the runs in this repo)

- **Streaming vs batch:** 1,916 hourly windows over Nov 1 to 21, 2022; maximum difference from the batch
  hourly table is 0. Spike hours cluster around the FTX collapse (SOL: 90 of 479 hours above its threshold).
- **Forecasting (test RMSE, log volatility):** "tomorrow = today" baseline 0.347; linear 0.317 (0.314 with
  events); random forest 0.334 (0.334); GBT 0.349 (0.330). Events give a small gain for the linear model
  (0.8%, interval excludes zero), none for the random forest, and a larger gain for GBT, which stays worse
  than the plain linear model. Most predictive power is volatility persistence.
- **Coverage vs volatility:** after removing trend and weekday effects, same-day correlation is about
  +0.11 (BTC, ETH, ADA) and 0.06 (SOL), with no clear lead or lag at daily resolution.

## Limitations

- The modeling table is about 7,000 rows; the large-scale work is in ingestion and the Spark feature jobs.
- GDELT article counts reflect GDELT's source mix and are market-wide, not per coin or per event.
- One test regime (2022 to Oct 2023); results are associations, not causal effects.
- SOL has no data before Aug 2020, ADA none before Apr 2018.

## Project layout

```
src/
  config.py                     paths, coins, date range, settings
  data_ingestion/               Binance klines download, GDELT pull, legacy price loader
  processing/                   csv_to_parquet, categorize_events, build_features,
                                stream_volatility, train_mllib
  analysis/                     event studies (pandas), make_figures
tests/                          unit tests (pytest)
outputs/                        results/ and figures/
data/                           raw, interim, parquet (not committed)
```