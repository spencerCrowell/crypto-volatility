"""
Extended event study. Builds on event_study.py (same events, same volatility measure, same matched-placebo idea)
and adds four checks that probe WHAT the main result means:

1. PRE / POST SPLIT
   Excess volatility is measured separately before the event time (-12h..0), right after (0..+12h) and later
   (+12h..+36h). If volatility is already elevated BEFORE the timestamp as much as after, the news is following
   the move, not causing it. The paired difference (post - pre) is tested directly.

2. LOCAL PLACEBO
   Placebo times are drawn two ways: from anywhere in the sample ("global", as in event_study.py) and from
   within +/- LOCAL_PLACEBO_DAYS of each event ("local"). Local placebos control for slow regime changes
   (e.g. a calming market after a crash), so agreement between the two means the result is not a regime artifact.
   Neither can remove selection of events INTO turbulent moments - the pre/post split is what speaks to that.

3. WINDOW SENSITIVITY + PER-YEAR BREAKDOWN
   Every result is computed for several event windows, and for the primary window by year, including a
   "no 2018" row (2018 was a crash year and can dominate).

4. DAY-LEVEL ANALYSIS
   GDELT timestamps are only roughly right at the hour level, but "this was a heavy-coverage day" is reliable.
   So volatility is also measured per UTC day (mean Parkinson variance, >= DAY_MIN_HOURS candles) for days
   -2..+2 around each event day, against a baseline of days -21..-4, with day-level matched placebos
   (same weekday/weekend type, away from all events).

5. POOLED ISOLATED EVENTS + COMMON EVENTS
   Isolated events are separated from every other event by >= 48h (hourly) / 3 days (daily), so they are
   independent observations and can be pooled across categories ("POOLED" rows, event set "isolated_pooled")
   for much more power on the key question (does volatility rise after the timestamp beyond what came before?).
   Pooling is only done for isolated events; pooling all events would double count overlapping days.
   Both placebo schemes are also evaluated on the SAME events (COMMON_EVENTS_ONLY): events lacking a valid
   placebo under either scheme are dropped from both, so global and local columns are directly comparable.

Statistics: one observation per event (excess averaged over coins). Bootstrap 95% CI, Wilcoxon signed-rank vs 0,
Holm correction across the 3 categories within each window / comparison / scheme. Effects are shown as the
% change in volatility, exp(log-excess) - 1. With this many cells, read patterns across windows and schemes
rather than any single p-value.

Outputs (outputs/results, outputs/figures): ext_* files.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from src import config
from src.analysis.event_study import (
    _day_type_key,
    _one_sample_row,
    build_event_anchors,
    build_pv_series,
    load_events,
    load_prices,
    select_events,
)

# ---------------------------------------------------------------------------
# Settings (edit here)
# ---------------------------------------------------------------------------
WINDOWS = {                       # hour offsets relative to event time, [lo, hi)
    "primary_-6_+6": (-6, 6),
    "pre_-12_0": (-12, 0),
    "post_0_+12": (0, 12),
    "post_+12_+36": (12, 36),
    "wide_-12_+12": (-12, 12),
    "post_0_+24": (0, 24),
}
PRIMARY = "primary_-6_+6"
PRE_POST = ("pre_-12_0", "post_0_+12", "post_+12_+36")   # (pre, post1, post2)
BASELINE = (-72, -24)                                    # hours
LOCAL_PLACEBO_DAYS = 60
LOCAL_MIN_CANDIDATES = 3

DAY_HORIZONS = (-2, -1, 0, 1, 2)
DAY_BASELINE = (-21, -4)                                 # days
DAY_MIN_HOURS = 18
DAY_EXCLUSION = 3                                        # placebo days >= this many days from any event day
DAY_DRAWS = 10
DAY_LOCAL_DAYS = 90

SCHEMES = ("placebo_global", "placebo_local")
COMMON_EVENTS_ONLY = True        # compare placebo schemes on identical events


# ---------------------------------------------------------------------------
# Window helpers
# ---------------------------------------------------------------------------
def _prefix(arr):
    return (np.concatenate([[0.0], np.cumsum(np.nan_to_num(arr))]),
            np.concatenate([[0], np.cumsum(~np.isnan(arr))]))


def _wmean(csum, ccnt, n, pos, lo, hi):
    """Mean of the array over offsets [lo, hi) from each position; NaN if coverage < WINDOW_MIN_COVERAGE."""
    a = np.clip(pos + lo, 0, n)
    b = np.clip(pos + hi, 0, n)
    s = csum[b] - csum[a]
    k = ccnt[b] - ccnt[a]
    return np.where(k >= config.WINDOW_MIN_COVERAGE * (hi - lo), s / np.maximum(k, 1), np.nan)


def _window_specs(windows):
    return {"base_mean": BASELINE, **{f"m_{k}": v for k, v in windows.items()}}


def _hourly_means_pandas(anchors, series, windows):
    specs = _window_specs(windows)
    out = anchors.copy()
    for c in specs:
        out[c] = np.nan
    for coin, (start, arr) in series.items():
        m = (out["coin"] == coin).to_numpy()
        if not m.any():
            continue
        pos = out.loc[m, "hour_idx"].to_numpy() - start
        csum, ccnt = _prefix(arr)
        for c, (lo, hi) in specs.items():
            out.loc[m, c] = _wmean(csum, ccnt, len(arr), pos, lo, hi)
    return out


def _hourly_means_spark(anchors, series, windows):
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    spark = (SparkSession.builder.appName("crypto-event-study-ext").master("local[*]")
             .config("spark.sql.shuffle.partitions", "8").config("spark.ui.enabled", "false").getOrCreate())
    specs = _window_specs(windows)
    lo = min(v[0] for v in specs.values())
    hi = max(v[1] for v in specs.values())

    candles = pd.concat([
        pd.DataFrame({"coin": coin, "h": (start + np.flatnonzero(~np.isnan(arr))).astype("int64"),
                      "pv": arr[~np.isnan(arr)]})
        for coin, (start, arr) in series.items()
    ], ignore_index=True)
    candles_sdf = spark.createDataFrame(candles)
    anchors_sdf = spark.createDataFrame(anchors[["anchor_id", "coin", "hour_idx"]].astype({"hour_idx": "int64"}))

    exploded = (anchors_sdf.withColumn("off", F.explode(F.sequence(F.lit(lo), F.lit(hi - 1))))
                .withColumn("h", F.col("hour_idx") + F.col("off")))
    joined = exploded.join(candles_sdf, on=["coin", "h"], how="inner")

    aggs = []
    for c, (l, h) in specs.items():
        cond = (F.col("off") >= l) & (F.col("off") < h)
        aggs += [F.sum(F.when(cond, F.col("pv"))).alias(f"{c}__s"),
                 F.count(F.when(cond, F.col("pv"))).alias(f"{c}__n")]
    agg = joined.groupBy("anchor_id").agg(*aggs).toPandas()

    out = anchors.merge(agg, on="anchor_id", how="left")
    for c, (l, h) in specs.items():
        ok = out[f"{c}__n"] >= config.WINDOW_MIN_COVERAGE * (h - l)
        out[c] = np.where(ok, out[f"{c}__s"] / out[f"{c}__n"].clip(lower=1), np.nan)
    return out.drop(columns=[f"{c}__{x}" for c in specs for x in ("s", "n")])


def compute_hourly_means(anchors, series, windows, backend):
    if backend == "spark":
        return _hourly_means_spark(anchors, series, windows)
    if backend == "pandas":
        return _hourly_means_pandas(anchors, series, windows)
    raise ValueError(f"Unknown backend: {backend}")


def add_log_ratios(w, windows):
    w = w.copy()
    for k in windows:
        ok = (w["base_mean"] > 0) & (w[f"m_{k}"] > 0)
        with np.errstate(all="ignore"):
            w[f"lr_{k}"] = np.where(ok, 0.5 * np.log(w[f"m_{k}"] / w["base_mean"]), np.nan)
    return w


def add_isolation_flags(ev):
    """Flag events with no OTHER selected event (any category) nearby.
    Placebo times are forced to be at least PLACEBO_EXCLUSION_HOURS (hourly) / DAY_EXCLUSION days (daily) from every
    event, so their windows are free of other events. An event whose window contains neighbouring events is not a
    like-for-like comparison: it picks up those neighbours' volatility. 'Isolated' events are the symmetric test."""
    def nearest_other(values):
        v = np.asarray(values)
        order = np.argsort(v, kind="stable")
        sv = v[order]
        gap_left = np.r_[np.inf, np.diff(sv)]
        gap_right = np.r_[np.diff(sv), np.inf]
        nearest = np.empty(len(v))
        nearest[order] = np.minimum(gap_left, gap_right)
        return nearest

    ev = ev.copy()
    ev["iso_hourly"] = nearest_other(ev["hour_idx"].to_numpy()) >= config.PLACEBO_EXCLUSION_HOURS
    ev["iso_daily"] = nearest_other(ev["hour_idx"].to_numpy() // 24) >= DAY_EXCLUSION
    return ev


def with_event_sets(df, flag_col):
    """Stack: all events, isolated events, and isolated events pooled across categories (category 'POOLED')."""
    iso = df[df[flag_col]]
    return pd.concat([df.assign(event_set="all"),
                      iso.assign(event_set="isolated"),
                      iso.assign(event_set="isolated_pooled", event_category="POOLED")], ignore_index=True)


def _common(df, keys, value_col):
    """Keep only rows whose `keys` have a non-NaN value under EVERY placebo scheme, so the schemes are
    compared on identical events (otherwise a scheme with fewer valid placebos is judged on a different sample)."""
    if not COMMON_EVENTS_ONLY:
        return df
    ok = df.dropna(subset=[value_col]).groupby(keys)["scheme"].nunique()
    good = ok[ok == len(SCHEMES)].index
    return df[df.set_index(keys).index.isin(good)]


# ---------------------------------------------------------------------------
# Placebo anchors (hourly): global and local
# ---------------------------------------------------------------------------
def build_placebo_anchors(ev, series, rng, windows, local_days=None, scheme="placebo_global"):
    """K placebo times per event and coin, same hour-of-day / weekday-weekend type, away from all events.
    local_days=None draws from the whole sample; otherwise only from within +/- local_days of the event."""
    event_hours = np.sort(ev["hour_idx"].to_numpy())
    k = config.PLACEBO_DRAWS_PER_EVENT
    pad_lo = -BASELINE[0]
    pad_hi = max(v[1] for v in windows.values())
    eids, coins, hours = [], [], []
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
            if local_days is not None:
                a = np.searchsorted(pool, h - 24 * local_days, "left")
                b = np.searchsorted(pool, h + 24 * local_days, "right")
                pool = pool[a:b]
                if len(pool) < LOCAL_MIN_CANDIDATES:
                    continue
            eids.append(np.full(k, eid))
            coins.append(np.full(k, coin))
            hours.append(rng.choice(pool, size=k, replace=True))
    if not eids:
        return pd.DataFrame(columns=["kind", "event_id", "coin", "hour_idx"])
    return pd.DataFrame({"kind": scheme, "event_id": np.concatenate(eids), "coin": np.concatenate(coins),
                         "hour_idx": np.concatenate(hours)})


# ---------------------------------------------------------------------------
# Excess over placebo (generic, used for hourly windows and day horizons)
# ---------------------------------------------------------------------------
def compute_excess_long(w, metric_cols, k_draws):
    """Long table: one row per (event, coin, metric, scheme) with the event value and excess over its placebos."""
    e = w[w["kind"] == "event"][["event_id", "coin"] + metric_cols]
    parts = []
    for scheme in SCHEMES:
        sub = w[w["kind"] == scheme]
        if sub.empty:
            continue
        p = sub.groupby(["event_id", "coin"])[metric_cols].agg(["mean", "count"])
        p.columns = [f"{c}__{s}" for c, s in p.columns]
        m = e.merge(p.reset_index(), on=["event_id", "coin"], how="left")
        for c in metric_cols:
            enough = m[f"{c}__count"] >= k_draws / 2
            ex = np.where(m[c].notna() & enough, m[c] - m[f"{c}__mean"], np.nan)
            parts.append(pd.DataFrame({"event_id": m["event_id"], "coin": m["coin"], "metric": c,
                                       "scheme": scheme, "event_value": m[c], "excess": ex}))
    return pd.concat(parts, ignore_index=True)


def pool_long(long, ev):
    """One observation per (event, metric, scheme): excess averaged over the coins available."""
    g = (long.groupby(["event_id", "metric", "scheme"])
         .agg(excess_pooled=("excess", "mean"), naive_pooled=("event_value", "mean"), n_coins=("excess", "count"))
         .reset_index())
    return g.merge(ev[["event_id", "event_category", "event_time", "intensity", "iso_hourly", "iso_daily"]],
                   on="event_id")


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def _pct(x):
    return (np.exp(x) - 1) * 100


def stats_table(df, group_cols, value_col, rng, holm_within):
    """Mean/CI/Wilcoxon per group, Holm-corrected across groups that share `holm_within` values."""
    rows = []
    for keys, g in df.groupby(group_cols):
        keys = keys if isinstance(keys, tuple) else (keys,)
        r = _one_sample_row(g[value_col], rng)
        r.update(dict(zip(group_cols, keys)))
        rows.append(r)
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for _, sub in out.groupby(holm_within):
        valid = sub["p_wilcoxon"].notna()
        if valid.any():
            out.loc[sub.index[valid], "p_holm"] = multipletests(sub.loc[valid, "p_wilcoxon"], method="holm")[1]
    for src, dst in (("mean_excess", "vol_change_pct"), ("ci_low", "ci_low_pct"),
                     ("ci_high", "ci_high_pct"), ("median_excess", "median_pct")):
        out[dst] = _pct(out[src])
    return out


def _clean_metric(s):
    return s.str.replace("lr_h", "", regex=False).str.replace("lr_", "", regex=False)


# ---------------------------------------------------------------------------
# Day-level analysis
# ---------------------------------------------------------------------------
def build_daily_series(series):
    """coin -> (start_day_idx, array of daily mean Parkinson variance; NaN if fewer than DAY_MIN_HOURS candles)."""
    out = {}
    for coin, (start, arr) in series.items():
        s = pd.Series(arr, index=np.arange(start, start + len(arr)) // 24)
        g = s.groupby(level=0)
        mean, cnt = g.mean(), g.count()
        mean[cnt < DAY_MIN_HOURS] = np.nan
        d0, d1 = int(mean.index.min()), int(mean.index.max())
        full = np.full(d1 - d0 + 1, np.nan)
        full[mean.index.to_numpy() - d0] = mean.to_numpy()
        out[coin] = (d0, full)
    return out


def _weekend_flag(day_idx):
    return ((np.asarray(day_idx) + 3) % 7 >= 5).astype(int)   # epoch day 0 was a Thursday


def build_day_anchors(ev, daily, rng):
    event_days = ev["hour_idx"].to_numpy() // 24
    sorted_days = np.sort(event_days)
    rows = []
    for coin, (d0, arr) in daily.items():
        dend = d0 + len(arr) - 1
        ok = (event_days >= d0) & (event_days <= dend)
        rows.append(pd.DataFrame({"kind": "event", "event_id": ev["event_id"].to_numpy()[ok], "coin": coin,
                                  "day_idx": event_days[ok]}))

        cand = np.arange(d0 - DAY_BASELINE[0], dend - max(DAY_HORIZONS) + 1)
        cand = cand[~np.isnan(arr[cand - d0])]
        i = np.searchsorted(sorted_days, cand)
        left = np.where(i > 0, cand - sorted_days[np.clip(i - 1, 0, None)], np.inf)
        right = np.where(i < len(sorted_days), sorted_days[np.clip(i, None, len(sorted_days) - 1)] - cand, np.inf)
        cand = cand[np.minimum(left, right) >= DAY_EXCLUSION]
        flags = _weekend_flag(cand)
        groups = {0: cand[flags == 0], 1: cand[flags == 1]}

        for scheme, local in (("placebo_global", None), ("placebo_local", DAY_LOCAL_DAYS)):
            eids, days = [], []
            for eid, d in zip(ev["event_id"].to_numpy()[ok], event_days[ok]):
                pool = groups[int(_weekend_flag(d))]
                if local is not None:
                    pool = pool[np.searchsorted(pool, d - local, "left"):np.searchsorted(pool, d + local, "right")]
                if len(pool) < LOCAL_MIN_CANDIDATES:
                    continue
                eids.append(np.full(DAY_DRAWS, eid))
                days.append(rng.choice(pool, size=DAY_DRAWS, replace=True))
            if eids:
                rows.append(pd.DataFrame({"kind": scheme, "event_id": np.concatenate(eids), "coin": coin,
                                          "day_idx": np.concatenate(days)}))
    return pd.concat(rows, ignore_index=True)


def day_metrics(anchors, daily):
    out = anchors.copy()
    for h in DAY_HORIZONS:
        out[f"lr_h{h}"] = np.nan
    for coin, (d0, arr) in daily.items():
        m = (out["coin"] == coin).to_numpy()
        if not m.any():
            continue
        pos = out.loc[m, "day_idx"].to_numpy() - d0
        csum, ccnt = _prefix(arr)
        base = _wmean(csum, ccnt, len(arr), pos, *DAY_BASELINE)
        for h in DAY_HORIZONS:
            p = pos + h
            v = np.where((p >= 0) & (p < len(arr)), arr[np.clip(p, 0, len(arr) - 1)], np.nan)
            with np.errstate(all="ignore"):
                out.loc[m, f"lr_h{h}"] = np.where((base > 0) & (v > 0), 0.5 * np.log(v / base), np.nan)
    return out


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
COLORS = {"placebo_global": "#1C7293", "placebo_local": "#E07A1F"}
LABELS = {"placebo_global": "global placebo", "placebo_local": f"local placebo (+/-{LOCAL_PLACEBO_DAYS}d)"}


def _ordered_cats(tbl):
    cats = sorted(c for c in tbl["event_category"].unique() if c != "POOLED")
    return cats + (["POOLED"] if (tbl["event_category"] == "POOLED").any() else [])


def plot_hourly_pre_post(tbl, path):
    cats = _ordered_cats(tbl)
    fig, axes = plt.subplots(1, len(cats), figsize=(5 * len(cats), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(PRE_POST))
    for ax, cat in zip(axes, cats):
        for j, scheme in enumerate(SCHEMES):
            d = (tbl[(tbl["event_category"] == cat) & (tbl["scheme"] == scheme)]
                 .set_index("window").reindex(PRE_POST))
            ax.bar(x + (j - 0.5) * 0.38, d["vol_change_pct"], 0.38, color=COLORS[scheme], label=LABELS[scheme],
                   yerr=[d["vol_change_pct"] - d["ci_low_pct"], d["ci_high_pct"] - d["vol_change_pct"]], capsize=3)
        ax.axhline(0, color="#444", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(["before\n-12h..0", "after\n0..+12h", "later\n+12..+36h"])
        ax.set_title(cat)
    axes[0].set_ylabel("Volatility change vs placebo (%)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Before vs after the event timestamp (95% bootstrap CI)", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_day_profile(tbl, path):
    cats = _ordered_cats(tbl)
    fig, axes = plt.subplots(1, len(cats), figsize=(5 * len(cats), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, cat in zip(axes, cats):
        for scheme in SCHEMES:
            d = tbl[(tbl["event_category"] == cat) & (tbl["scheme"] == scheme)].copy()
            d["h"] = d["horizon"].astype(int)
            d = d.sort_values("h")
            ax.plot(d["h"], d["vol_change_pct"], marker="o", color=COLORS[scheme], label=LABELS[scheme])
            ax.fill_between(d["h"], d["ci_low_pct"], d["ci_high_pct"], color=COLORS[scheme], alpha=0.15)
        ax.axhline(0, color="#444", lw=0.8)
        ax.axvline(0, color="#E63946", lw=1, ls="--")
        ax.set_xticks(list(DAY_HORIZONS))
        ax.set_xlabel("Days relative to event day")
        ax.set_title(cat)
    axes[0].set_ylabel("Daily volatility change vs placebo (%)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Day-level volatility around heavy-coverage days (95% bootstrap CI)", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def _cell(r):
    if pd.isna(r["vol_change_pct"]):
        return "n/a"
    p = "n/a" if pd.isna(r["p_holm"]) else f"{r['p_holm']:.2g}"
    return f"{r['vol_change_pct']:+.1f}% (p={p}, n={int(r['n'])})"


SET_LABELS = {"all": "all events", "isolated": "isolated events",
              "isolated_pooled": "isolated events, ALL CATEGORIES POOLED"}


def _show(tbl, index, columns="scheme", sets=("all", "isolated", "isolated_pooled")):
    blocks = []
    for es in sets:
        sub = tbl[tbl["event_set"] == es]
        if sub.empty:
            continue
        t = sub.assign(cell=sub.apply(_cell, axis=1))
        blocks.append(f"[{SET_LABELS[es]}]\n" + t.pivot(index=index, columns=columns, values="cell").to_string())
    return "\n\n".join(blocks)


def run(top_quantile=None, backend=None, tag="", make_plots=True):
    top_quantile = top_quantile or config.EVENT_TOP_QUANTILE
    backend = backend or ("spark" if config.USE_SPARK else "pandas")
    rng = np.random.default_rng(config.RANDOM_SEED)
    config.ensure_data_dirs_exist()
    out_dir, fig_dir = config.RESULTS_DIR, config.FIGURES_DIR

    prices, events = load_prices(), load_events()
    series = build_pv_series(prices)
    ev = add_isolation_flags(select_events(events, top_quantile))
    print(f"\n=== Extended event study (days above the {top_quantile:.0%} percentile, backend={backend}) ===")
    print("Selected events:", ev["event_category"].value_counts().to_dict())
    print("Isolated for hourly analysis (no other event within "
          f"{config.PLACEBO_EXCLUSION_HOURS}h):", ev[ev["iso_hourly"]]["event_category"].value_counts().to_dict())
    print(f"Isolated for day-level analysis (no other event within {DAY_EXCLUSION} days):",
          ev[ev["iso_daily"]]["event_category"].value_counts().to_dict())

    # ---------------- hourly: windows x placebo schemes ----------------
    anchors = pd.concat([
        build_event_anchors(ev, series),
        build_placebo_anchors(ev, series, rng, WINDOWS, None, "placebo_global"),
        build_placebo_anchors(ev, series, rng, WINDOWS, LOCAL_PLACEBO_DAYS, "placebo_local"),
    ], ignore_index=True)
    anchors["anchor_id"] = np.arange(len(anchors))
    w = add_log_ratios(compute_hourly_means(anchors, series, WINDOWS, backend), WINDOWS)
    long = compute_excess_long(w, [f"lr_{k}" for k in WINDOWS], config.PLACEBO_DRAWS_PER_EVENT)
    pooled = _common(pool_long(long, ev), ["event_id", "metric"], "excess_pooled")
    pooled["window"] = _clean_metric(pooled["metric"])
    kept = pooled[pooled["metric"] == f"lr_{PRIMARY}"].dropna(subset=["excess_pooled"])
    print("Events with a valid placebo under both schemes (primary window):",
          kept.drop_duplicates("event_id")["event_category"].value_counts().to_dict())
    pooled_sets = with_event_sets(pooled, "iso_hourly")

    robustness = stats_table(pooled_sets, ["event_set", "event_category", "window", "scheme"], "excess_pooled", rng,
                             ["event_set", "window", "scheme"])

    wide = pooled.pivot_table(index=["event_id", "scheme"], columns="window", values="excess_pooled").reset_index()
    pre, post1, post2 = PRE_POST
    diffs = pd.concat([
        wide[["event_id", "scheme"]].assign(comparison=label, diff=wide[post] - wide[pre])
        for label, post in (("post(0..12h) - pre(-12..0h)", post1), ("later(12..36h) - pre(-12..0h)", post2))
    ])
    diffs = _common(diffs.merge(ev[["event_id", "event_category", "iso_hourly"]], on="event_id"),
                    ["event_id", "comparison"], "diff")
    prepost = stats_table(with_event_sets(diffs, "iso_hourly"),
                          ["event_set", "event_category", "comparison", "scheme"], "diff", rng,
                          ["event_set", "comparison", "scheme"])

    prim = pooled[pooled["window"] == PRIMARY].copy()
    prim["year"] = pd.to_datetime(prim["event_time"], utc=True).dt.year
    subsets = [("all years", prim), ("excluding 2018", prim[prim["year"] != 2018])]
    subsets += [(str(y), prim[prim["year"] == y]) for y in sorted(prim["year"].unique())]
    by_year = pd.concat([stats_table(with_event_sets(sub, "iso_hourly").assign(subset=name),
                                     ["event_set", "subset", "event_category", "scheme"], "excess_pooled", rng,
                                     ["event_set", "subset", "scheme"]) for name, sub in subsets])

    # ---------------- day level ----------------
    daily = build_daily_series(series)
    day_anchors = build_day_anchors(ev, daily, rng)
    day_anchors["anchor_id"] = np.arange(len(day_anchors))
    dm = day_metrics(day_anchors, daily)
    day_long = compute_excess_long(dm, [f"lr_h{h}" for h in DAY_HORIZONS], DAY_DRAWS)
    day_pooled = _common(pool_long(day_long, ev), ["event_id", "metric"], "excess_pooled")
    day_pooled["horizon"] = _clean_metric(day_pooled["metric"])
    day_tbl = stats_table(with_event_sets(day_pooled, "iso_daily"), ["event_set", "event_category", "horizon", "scheme"],
                          "excess_pooled", rng, ["event_set", "horizon", "scheme"])

    dwide = day_pooled.pivot_table(index=["event_id", "scheme"], columns="horizon", values="excess_pooled").reset_index()
    pre_days = [str(h) for h in DAY_HORIZONS if h < 0]
    post_days = [str(h) for h in DAY_HORIZONS if h >= 0]
    dd = dwide[["event_id", "scheme"]].assign(
        comparison=f"post(days 0..+{max(DAY_HORIZONS)}) - pre(days {min(DAY_HORIZONS)}..-1)",
        diff=dwide[post_days].mean(axis=1) - dwide[pre_days].mean(axis=1))
    dd = _common(dd.merge(ev[["event_id", "event_category", "iso_daily"]], on="event_id"),
                 ["event_id", "comparison"], "diff")
    day_prepost = stats_table(with_event_sets(dd, "iso_daily"), ["event_set", "event_category", "comparison", "scheme"],
                              "diff", rng, ["event_set", "comparison", "scheme"])

    # ---------------- save ----------------
    ev.to_csv(out_dir / f"ext_events{tag}.csv", index=False)
    robustness.to_csv(out_dir / f"ext_window_sensitivity{tag}.csv", index=False)
    prepost.to_csv(out_dir / f"ext_pre_post_diff{tag}.csv", index=False)
    by_year.to_csv(out_dir / f"ext_by_year{tag}.csv", index=False)
    day_tbl.to_csv(out_dir / f"ext_day_level{tag}.csv", index=False)
    day_prepost.to_csv(out_dir / f"ext_day_pre_post_diff{tag}.csv", index=False)
    pooled.to_csv(out_dir / f"ext_hourly_event_level{tag}.csv", index=False)

    # ---------------- print ----------------
    order = {k: i for i, k in enumerate(WINDOWS)}
    rb = robustness.assign(_o=robustness["window"].map(order)).sort_values(["event_category", "_o"]).drop(columns="_o")
    print("\n1) WINDOW SENSITIVITY - % volatility change vs placebo (Holm p within window/scheme; n = events)")
    print(_show(rb, ["event_category", "window"]))
    print("\n2) PRE vs POST - paired difference in excess (positive = volatility rose more after the timestamp)")
    print(_show(prepost, ["event_category", "comparison"]))
    print("\n3) PRIMARY WINDOW BY YEAR (all events; descriptive, p-values not for headline claims)")
    print(_show(by_year, ["event_category", "subset"], sets=("all",)))
    print("\n4) DAY LEVEL - daily volatility change by day relative to the event day")
    print(_show(day_tbl, ["event_category", "horizon"]))
    print("\n   Day-level pre vs post difference")
    print(_show(day_prepost, ["event_category", "comparison"]))

    if make_plots:
        for es, members in (("all", ["all"]), ("isolated", ["isolated", "isolated_pooled"])):
            plot_hourly_pre_post(robustness[robustness["event_set"].isin(members) & robustness["window"].isin(PRE_POST)],
                                 fig_dir / f"ext_hourly_pre_post_{es}{tag}.png")
            plot_day_profile(day_tbl[day_tbl["event_set"].isin(members)], fig_dir / f"ext_day_profile_{es}{tag}.png")
        print(f"\nSaved figures to {fig_dir}")
    print(f"Saved tables to {out_dir}")
    return {"robustness": robustness, "prepost": prepost, "by_year": by_year, "day": day_tbl,
            "day_prepost": day_prepost, "events": ev}


if __name__ == "__main__":
    run()
    for q in config.SENSITIVITY_QUANTILES:
        run(top_quantile=q, tag=f"_top{int(round(q * 100))}", make_plots=False)