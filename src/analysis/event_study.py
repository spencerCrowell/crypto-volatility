"""
Event study: do crypto-specific news events (by category) move volatility?

DESIGN (and why)
----------------
Volatility measure
    Parkinson variance per hourly candle, (ln(High/Low))^2 / (4 ln 2). It uses
    the full candle range, so a short window holds 6-12 useful observations
    instead of the 6-12 noisy squared returns close-to-close would give.

Events
    The GDELT pull is capped at 250 articles per 30-day chunk, so article
    counts say nothing about overall news volume. But the number of articles
    on a single day is still informative: a major story fills many of the
    ranked slots. So per category an "event" is a day in the top
    EVENT_TOP_QUANTILE of that category's daily article counts, timestamped at
    the first article that day and thinned to >= EVENT_MIN_SEPARATION_HOURS
    apart. The day's article count is kept as the event's `intensity`.

Metric (per event, per coin)
    log_ratio = 0.5 * ln( mean variance in EVENT_WINDOW / mean variance in BASELINE_WINDOW )
    = the log change in volatility. The event window straddles the timestamp
    (default -6h..+6h) because GDELT's `seendate` is when an article was first
    SEEN, which often lags the underlying news, and crypto news often reports
    moves that already started.

Matched placebo (the key piece)
    Crypto volatility has strong time-of-day and weekday/weekend patterns, and
    news timestamps cluster in daytime hours. A naive before/after comparison
    would show "volatility rises around events" even with zero real effect.
    So every event gets PLACEBO_DRAWS_PER_EVENT placebo times drawn from the
    same coin at the SAME UTC hour-of-day and the same weekday/weekend type,
    at least PLACEBO_EXCLUSION_HOURS away from any selected event.
        excess = event log_ratio - mean(matched placebo log_ratio)
    Excess > 0 means volatility rose more around the event than around
    comparable ordinary times. exp(excess) - 1 is the % volatility change.

Statistics
    One observation per event (excess averaged across the coins available at
    that time, because coins move together and are not independent).
    Per category: mean, bootstrap 95% CI, Wilcoxon signed-rank vs 0 (Holm
    corrected). Across categories: Kruskal-Wallis, ANOVA, pairwise
    Mann-Whitney (Holm). Dose-response: Spearman(intensity, excess).

Backends
    The window means can be computed with pandas (default) or PySpark
    (config.USE_SPARK = True). The Spark version explodes each anchor time into
    hourly offsets and equi-joins to the candle table (coin, hour), then does
    conditional aggregation - a genuine distributed join + aggregation. Both
    give the same numbers.
"""

import itertools
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src import config

_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")
_ONE_HOUR = pd.Timedelta(hours=1)


def _to_hour_idx(ts):
    """Hours since the Unix epoch (UTC) for a tz-aware Series/Index/Timestamp (floors to the hour)."""
    return (ts - _EPOCH) // _ONE_HOUR


def _from_hour_idx(idx):
    return _EPOCH + pd.to_timedelta(idx, unit="h")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_prices() -> pd.DataFrame:
    """Hourly candles for config.COINS with a Parkinson variance column `pv`."""
    clean = config.INTERIM_DIR / "price_clean.parquet"
    filtered = config.INTERIM_DIR / "price_filtered.parquet"
    path = clean if clean.exists() else filtered
    if not path.exists():
        raise FileNotFoundError(f"No price data in {config.INTERIM_DIR}. Run fetch_price_data.py first.")

    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df[df["coin"].isin(config.COINS)].sort_values(["coin", "date"]).reset_index(drop=True)
    with np.errstate(all="ignore"):
        df["pv"] = (np.log(df["high"] / df["low"]) ** 2) / (4 * np.log(2))
    df["pv"] = df["pv"].replace([np.inf, -np.inf], np.nan)
    return df


def load_events() -> pd.DataFrame:
    path = config.INTERIM_DIR / "events_clean.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run categorize_events.py first.")
    df = pd.read_parquet(path)
    df["seendate"] = pd.to_datetime(df["seendate"], utc=True)
    return df


def build_pv_series(prices: pd.DataFrame) -> dict:
    """coin -> (start_hour_idx, array of pv on a gap-filled hourly grid; NaN = missing candle)."""
    out = {}
    for coin, g in prices.groupby("coin"):
        h = np.asarray(_to_hour_idx(g["date"]), dtype="int64")
        pv = g["pv"].to_numpy(dtype=float)
        keep = ~pd.Series(h).duplicated().to_numpy()
        h, pv = h[keep], pv[keep]
        start, end = int(h.min()), int(h.max())
        arr = np.full(end - start + 1, np.nan)
        arr[h - start] = pv
        out[coin] = (start, arr)
    return out


# ---------------------------------------------------------------------------
# Events and anchors
# ---------------------------------------------------------------------------
def select_events(events: pd.DataFrame, top_quantile: float) -> pd.DataFrame:
    """Pick major-news days per category (see module docstring). Returns one row per event."""
    min_sep = pd.Timedelta(hours=config.EVENT_MIN_SEPARATION_HOURS)
    rows = []
    for cat, g in events.groupby("event_category"):
        g = g.assign(hour=g["seendate"].dt.floor("h"), day=g["seendate"].dt.floor("D"))
        per_day = g.groupby("day").agg(first_hour=("hour", "min"), n_articles=("seendate", "size"))

        # Peak coverage hour per day (ties -> earliest). The FIRST article of a busy day almost always lands just
        # after midnight UTC, so it mostly records the calendar day rather than when the story broke.
        hourly = g.groupby(["day", "hour"]).size().rename("n").reset_index()
        peak = (hourly.sort_values(["day", "n", "hour"], ascending=[True, False, True])
                .drop_duplicates("day").set_index("day")["hour"])
        per_day["peak_hour"] = peak
        time_col = "peak_hour" if config.EVENT_TIME_METHOD == "peak_hour" else "first_hour"

        thr = max(per_day["n_articles"].quantile(top_quantile), config.EVENT_MIN_DAILY_ARTICLES)
        chosen = per_day[per_day["n_articles"] >= thr].sort_values(time_col)
        last = None
        for _, r in chosen.iterrows():
            t = r[time_col]
            if last is None or (t - last) >= min_sep:
                rows.append({"event_category": cat, "event_time": t, "intensity": int(r["n_articles"])})
                last = t
    ev = pd.DataFrame(rows).sort_values(["event_time", "event_category"]).reset_index(drop=True)
    ev["event_id"] = np.arange(len(ev))
    ev["hour_idx"] = np.asarray(_to_hour_idx(ev["event_time"]), dtype="int64")
    return ev


def build_event_anchors(ev: pd.DataFrame, series: dict) -> pd.DataFrame:
    parts = []
    for coin, (start, arr) in series.items():
        end = start + len(arr) - 1
        h = ev["hour_idx"].to_numpy()
        ok = (h >= start) & (h <= end)
        parts.append(pd.DataFrame({"kind": "event", "event_id": ev["event_id"].to_numpy()[ok],
                                   "coin": coin, "hour_idx": h[ok]}))
    return pd.concat(parts, ignore_index=True)


def _day_type_key(hour_idx):
    """Combines UTC hour-of-day with weekday/weekend (epoch day 0 was a Thursday)."""
    hour_idx = np.asarray(hour_idx)
    weekend = (((hour_idx // 24) + 3) % 7) >= 5
    return (hour_idx % 24) * 2 + weekend.astype(int)


def build_placebo_anchors(ev: pd.DataFrame, series: dict, rng: np.random.Generator) -> pd.DataFrame:
    """For each event and coin: K placebo times with the same hour-of-day / day type, away from all events."""
    event_hours = np.sort(ev["hour_idx"].to_numpy())
    k = config.PLACEBO_DRAWS_PER_EVENT
    pad_lo = -config.BASELINE_WINDOW_HOURS[0]
    pad_hi = config.EVENT_WINDOW_HOURS[1]
    parts = []
    for coin, (start, arr) in series.items():
        end = start + len(arr) - 1
        cand = np.arange(start + pad_lo, end - pad_hi + 1)
        cand = cand[~np.isnan(arr[cand - start])]

        i = np.searchsorted(event_hours, cand)
        left = np.where(i > 0, cand - event_hours[np.clip(i - 1, 0, None)], np.inf)
        right = np.where(i < len(event_hours), event_hours[np.clip(i, None, len(event_hours) - 1)] - cand, np.inf)
        cand = cand[np.minimum(left, right) >= config.PLACEBO_EXCLUSION_HOURS]

        keys = _day_type_key(cand)
        groups = {key: cand[keys == key] for key in np.unique(keys)}

        for eid, h in zip(ev["event_id"].to_numpy(), ev["hour_idx"].to_numpy()):
            if h < start or h > end:
                continue
            pool = groups.get(int(_day_type_key(h)))
            if pool is None or len(pool) == 0:
                continue
            draws = rng.choice(pool, size=k, replace=True)
            parts.append(pd.DataFrame({"kind": "placebo", "event_id": eid, "coin": coin, "hour_idx": draws}))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# Window means (two interchangeable backends)
# ---------------------------------------------------------------------------
def _window_means_pandas(anchors: pd.DataFrame, series: dict) -> pd.DataFrame:
    out = anchors.copy()
    out["base_mean"] = np.nan
    out["event_mean"] = np.nan
    bl, bh = config.BASELINE_WINDOW_HOURS
    el, eh = config.EVENT_WINDOW_HOURS

    for coin, (start, arr) in series.items():
        m = (out["coin"] == coin).to_numpy()
        if not m.any():
            continue
        pos = out.loc[m, "hour_idx"].to_numpy() - start
        csum = np.concatenate([[0.0], np.cumsum(np.nan_to_num(arr))])
        ccnt = np.concatenate([[0], np.cumsum(~np.isnan(arr))])
        n_total = len(arr)

        def wmean(lo, hi):
            a = np.clip(pos + lo, 0, n_total)
            b = np.clip(pos + hi, 0, n_total)
            s = csum[b] - csum[a]
            n = ccnt[b] - ccnt[a]
            return np.where(n >= config.WINDOW_MIN_COVERAGE * (hi - lo), s / np.maximum(n, 1), np.nan)

        out.loc[m, "base_mean"] = wmean(bl, bh)
        out.loc[m, "event_mean"] = wmean(el, eh)
    return out


def _window_means_spark(anchors: pd.DataFrame, series: dict) -> pd.DataFrame:
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)  # avoids worker-python mismatches on Windows
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    spark = (SparkSession.builder.appName("crypto-event-study").master("local[*]")
             .config("spark.sql.shuffle.partitions", "8").config("spark.ui.enabled", "false")
             .getOrCreate())

    candles = pd.concat([
        pd.DataFrame({"coin": coin, "h": (start + np.flatnonzero(~np.isnan(arr))).astype("int64"),
                      "pv": arr[~np.isnan(arr)]})
        for coin, (start, arr) in series.items()
    ], ignore_index=True)

    bl, bh = config.BASELINE_WINDOW_HOURS
    el, eh = config.EVENT_WINDOW_HOURS
    lo, hi = min(bl, el), max(bh, eh)

    candles_sdf = spark.createDataFrame(candles)
    anchors_sdf = spark.createDataFrame(anchors[["anchor_id", "coin", "hour_idx"]].astype({"hour_idx": "int64"}))

    # Explode each anchor into the hourly offsets it needs, then equi-join on (coin, hour).
    exploded = (anchors_sdf
                .withColumn("off", F.explode(F.sequence(F.lit(lo), F.lit(hi - 1))))
                .withColumn("h", F.col("hour_idx") + F.col("off")))
    joined = exploded.join(candles_sdf, on=["coin", "h"], how="inner")

    in_base = (F.col("off") >= bl) & (F.col("off") < bh)
    in_event = (F.col("off") >= el) & (F.col("off") < eh)
    agg = joined.groupBy("anchor_id").agg(
        F.sum(F.when(in_base, F.col("pv"))).alias("b_sum"),
        F.count(F.when(in_base, F.col("pv"))).alias("b_n"),
        F.sum(F.when(in_event, F.col("pv"))).alias("e_sum"),
        F.count(F.when(in_event, F.col("pv"))).alias("e_n"),
    ).toPandas()

    out = anchors.merge(agg, on="anchor_id", how="left")
    ok_b = out["b_n"] >= config.WINDOW_MIN_COVERAGE * (bh - bl)
    ok_e = out["e_n"] >= config.WINDOW_MIN_COVERAGE * (eh - el)
    out["base_mean"] = np.where(ok_b, out["b_sum"] / out["b_n"].clip(lower=1), np.nan)
    out["event_mean"] = np.where(ok_e, out["e_sum"] / out["e_n"].clip(lower=1), np.nan)
    return out.drop(columns=["b_sum", "b_n", "e_sum", "e_n"])


def compute_window_means(anchors: pd.DataFrame, series: dict, backend: str) -> pd.DataFrame:
    if backend == "spark":
        return _window_means_spark(anchors, series)
    if backend == "pandas":
        return _window_means_pandas(anchors, series)
    raise ValueError(f"Unknown backend: {backend}")


def add_log_ratio(w: pd.DataFrame) -> pd.DataFrame:
    w = w.copy()
    ok = (w["base_mean"] > 0) & (w["event_mean"] > 0)
    with np.errstate(all="ignore"):
        w["log_ratio"] = np.where(ok, 0.5 * np.log(w["event_mean"] / w["base_mean"]), np.nan)
    return w


# ---------------------------------------------------------------------------
# Excess over matched placebo
# ---------------------------------------------------------------------------
def compute_excess(w: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """One row per (event, coin): event log_ratio, placebo mean, excess."""
    e = w[w["kind"] == "event"][["event_id", "coin", "log_ratio"]].rename(columns={"log_ratio": "event_lr"})
    p = (w[w["kind"] == "placebo"].groupby(["event_id", "coin"])["log_ratio"]
         .agg(placebo_mean="mean", placebo_n="count").reset_index())
    m = e.merge(p, on=["event_id", "coin"], how="left")
    enough = m["placebo_n"] >= config.PLACEBO_DRAWS_PER_EVENT / 2
    m["excess"] = np.where(m["event_lr"].notna() & enough, m["event_lr"] - m["placebo_mean"], np.nan)
    return m.merge(ev[["event_id", "event_category", "event_time", "intensity"]], on="event_id")


def pool_events(per_coin: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """One row per event: excess (and naive, un-matched change) averaged across available coins."""
    g = per_coin.groupby("event_id").agg(excess_pooled=("excess", "mean"), naive_pooled=("event_lr", "mean"),
                                         n_coins=("excess", "count")).reset_index()
    return ev.merge(g, on="event_id", how="left")


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def _one_sample_row(x, rng) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 5:
        return {"n": n, "mean_excess": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                "median_excess": np.nan, "share_positive": np.nan, "p_wilcoxon": np.nan}
    boots = x[rng.integers(0, n, size=(config.BOOTSTRAP_RESAMPLES, n))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    try:
        p = stats.wilcoxon(x).pvalue
    except ValueError:
        p = np.nan
    return {"n": n, "mean_excess": x.mean(), "ci_low": lo, "ci_high": hi, "median_excess": np.median(x),
            "share_positive": float((x > 0).mean()), "p_wilcoxon": p}


def _add_holm(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    valid = df["p_wilcoxon"].notna()
    df["p_holm"] = np.nan
    if valid.any():
        df.loc[valid, "p_holm"] = multipletests(df.loc[valid, "p_wilcoxon"], method="holm")[1]
    return df


def summarize(per_coin: pd.DataFrame, event_level: pd.DataFrame, rng) -> tuple:
    pooled = []
    for cat, g in event_level.groupby("event_category"):
        row = _one_sample_row(g["excess_pooled"], rng)
        row.update(event_category=cat, mean_naive=g["naive_pooled"].mean())
        pooled.append(row)
    pooled = _add_holm(pd.DataFrame(pooled))

    by_coin = []
    for (cat, coin), g in per_coin.groupby(["event_category", "coin"]):
        row = _one_sample_row(g["excess"], rng)
        row.update(event_category=cat, coin=coin, mean_naive=g["event_lr"].mean())
        by_coin.append(row)
    by_coin = _add_holm(pd.DataFrame(by_coin))
    return pooled, by_coin


def compare_categories(event_level: pd.DataFrame) -> pd.DataFrame:
    groups = {c: g["excess_pooled"].dropna().to_numpy() for c, g in event_level.groupby("event_category")}
    rows = []
    kw = stats.kruskal(*groups.values())
    an = stats.f_oneway(*groups.values())
    rows.append({"test": "Kruskal-Wallis (all categories)", "comparison": "all", "statistic": kw.statistic,
                 "p_value": kw.pvalue, "p_holm": np.nan})
    rows.append({"test": "One-way ANOVA (all categories)", "comparison": "all", "statistic": an.statistic,
                 "p_value": an.pvalue, "p_holm": np.nan})
    pairs = list(itertools.combinations(groups, 2))
    res = [stats.mannwhitneyu(groups[a], groups[b], alternative="two-sided") for a, b in pairs]
    holm = multipletests([r.pvalue for r in res], method="holm")[1]
    for (a, b), r, ph in zip(pairs, res, holm):
        rows.append({"test": "Mann-Whitney U (pairwise)", "comparison": f"{a} vs {b}", "statistic": r.statistic,
                     "p_value": r.pvalue, "p_holm": ph})
    return pd.DataFrame(rows)


def dose_response(event_level: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cat, g in event_level.groupby("event_category"):
        d = g.dropna(subset=["excess_pooled"])
        if len(d) >= 5 and d["intensity"].nunique() > 1:
            rho, p = stats.spearmanr(d["intensity"], d["excess_pooled"])
        else:
            rho, p = np.nan, np.nan
        rows.append({"event_category": cat, "n": len(d), "spearman_rho": rho, "p_value": p})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Event-time profiles and plots
# ---------------------------------------------------------------------------
def compute_profiles(w: pd.DataFrame, series: dict, ev: pd.DataFrame) -> tuple:
    """Median sqrt(hourly variance / baseline variance) at each hour relative to the event/placebo time."""
    offs = np.arange(config.PROFILE_HOURS[0], config.PROFILE_HOURS[1] + 1)
    cat_of = ev.set_index("event_id")["event_category"]
    w = w[w["base_mean"] > 0].copy()
    w["event_category"] = w["event_id"].map(cat_of)

    profiles = {}
    for kind in ("event", "placebo"):
        for cat in sorted(ev["event_category"].unique()):
            mats = []
            for coin, (start, arr) in series.items():
                sub = w[(w["kind"] == kind) & (w["event_category"] == cat) & (w["coin"] == coin)]
                if sub.empty:
                    continue
                pos = sub["hour_idx"].to_numpy()[:, None] - start + offs[None, :]
                vals = np.full(pos.shape, np.nan)
                inside = (pos >= 0) & (pos < len(arr))
                vals[inside] = arr[pos[inside]]
                mats.append(np.sqrt(vals / sub["base_mean"].to_numpy()[:, None]))
            profiles[(kind, cat)] = np.nanmedian(np.vstack(mats), axis=0) if mats else np.full(len(offs), np.nan)
    return offs, profiles


def plot_profiles(offs, profiles, categories, path):
    fig, axes = plt.subplots(1, len(categories), figsize=(5 * len(categories), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, cat in zip(axes, categories):
        ax.axvspan(*config.EVENT_WINDOW_HOURS, color="#3FE0C5", alpha=0.15, label="event window")
        ax.plot(offs, profiles[("placebo", cat)], color="#8A97A5", lw=1.8, label="matched placebo")
        ax.plot(offs, profiles[("event", cat)], color="#1C7293", lw=2.2, label="events")
        ax.axvline(0, color="#E63946", lw=1, ls="--")
        ax.set_title(cat)
        ax.set_xlabel("Hours relative to event time")
    axes[0].set_ylabel("Median volatility vs. pre-event baseline")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Volatility around events vs. matched placebo times", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_excess(pooled: pd.DataFrame, path):
    d = pooled.sort_values("mean_excess", ascending=False)
    pct = (np.exp(d["mean_excess"]) - 1) * 100
    lo = (np.exp(d["ci_low"]) - 1) * 100
    hi = (np.exp(d["ci_high"]) - 1) * 100
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(d["event_category"], pct, color="#1C7293", yerr=[pct - lo, hi - pct], capsize=6)
    ax.axhline(0, color="#444", lw=0.8)
    span = max(hi.max(), 0) - min(lo.min(), 0)
    for i, (n, p, top) in enumerate(zip(d["n"], d["p_holm"], hi)):
        ax.text(i, max(top, 0) + 0.02 * span, f"n={n}\np(Holm)={p:.3g}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(min(lo.min(), 0) - 0.05 * span, max(hi.max(), 0) + 0.15 * span)
    ax.set_ylabel("Volatility change vs. matched placebo (%)")
    ax.set_title("Excess volatility around events, by category (95% bootstrap CI)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run(top_quantile=None, backend=None, tag="", make_plots=True) -> dict:
    top_quantile = top_quantile or config.EVENT_TOP_QUANTILE
    backend = backend or ("spark" if config.USE_SPARK else "pandas")
    rng = np.random.default_rng(config.RANDOM_SEED)
    config.ensure_data_dirs_exist()

    prices, events = load_prices(), load_events()
    series = build_pv_series(prices)
    ev = select_events(events, top_quantile)
    print(f"\n=== Event study (days above the {top_quantile:.0%} percentile of daily article counts, backend={backend}) ===")
    print("Selected events:", ev["event_category"].value_counts().to_dict())

    anchors = pd.concat([build_event_anchors(ev, series), build_placebo_anchors(ev, series, rng)], ignore_index=True)
    anchors["anchor_id"] = np.arange(len(anchors))
    w = add_log_ratio(compute_window_means(anchors, series, backend))

    per_coin = compute_excess(w, ev)
    event_level = pool_events(per_coin, ev)
    pooled, by_coin = summarize(per_coin, event_level, rng)
    tests = compare_categories(event_level.dropna(subset=["excess_pooled"]))
    dose = dose_response(event_level)

    out_dir = config.RESULTS_DIR
    ev.to_csv(out_dir / f"event_study_events{tag}.csv", index=False)
    event_level.to_csv(out_dir / f"event_study_event_level{tag}.csv", index=False)
    pooled.to_csv(out_dir / f"event_study_summary{tag}.csv", index=False)
    by_coin.to_csv(out_dir / f"event_study_summary_by_coin{tag}.csv", index=False)
    tests.to_csv(out_dir / f"event_study_category_tests{tag}.csv", index=False)
    dose.to_csv(out_dir / f"event_study_dose_response{tag}.csv", index=False)

    show = pooled.assign(vol_change_pct=(np.exp(pooled["mean_excess"]) - 1) * 100,
                         ci_low_pct=(np.exp(pooled["ci_low"]) - 1) * 100,
                         ci_high_pct=(np.exp(pooled["ci_high"]) - 1) * 100,
                         naive_pct=(np.exp(pooled["mean_naive"]) - 1) * 100)
    print("\nPooled across coins (one observation per event):")
    print(show[["event_category", "n", "vol_change_pct", "ci_low_pct", "ci_high_pct", "share_positive",
                "p_holm", "naive_pct"]].round(3).to_string(index=False))
    print("\nBetween-category tests:")
    print(tests.round(4).to_string(index=False))
    print("\nDose-response (article count vs excess):")
    print(dose.round(4).to_string(index=False))

    if make_plots:
        offs, profiles = compute_profiles(w, series, ev)
        cats = sorted(ev["event_category"].unique())
        plot_profiles(offs, profiles, cats, config.FIGURES_DIR / f"event_profiles{tag}.png")
        plot_excess(pooled, config.FIGURES_DIR / f"event_excess_by_category{tag}.png")
        print(f"\nSaved figures to {config.FIGURES_DIR}")
    print(f"Saved tables to {out_dir}")
    return {"events": ev, "windows": w, "per_coin": per_coin, "event_level": event_level, "pooled": pooled}


if __name__ == "__main__":
    run()
    for q in config.SENSITIVITY_QUANTILES:
        run(top_quantile=q, tag=f"_top{int(round(q * 100))}", make_plots=False)