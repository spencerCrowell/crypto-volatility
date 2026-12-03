"""
EDA and results figures for the report (static PNGs, light surface).

Reads : data/parquet/daily_features, outputs/results/mllib_metrics.csv, mllib_predictions.csv
Writes: outputs/figures/fig1_trends.png ... fig6_predictions.png and outputs/results/eda_stats.txt

Fixed colour per coin (never re-assigned). Palette validated: normal-vision and colour-vision-deficiency
separation pass; three hues sit below 3:1 contrast on white, so every series also has a legend entry and a
direct end label in text ink.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, NullFormatter

from src import config

COIN_ORDER = ["BTC", "ETH", "SOL", "ADA"]
COIN_COLORS = {"BTC": "#257de0", "ETH": "#f47230", "SOL": "#00b894", "ADA": "#f2a600"}
INK, INK_2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#cfcfcf", "#8a8a8a"
SERIES_A, SERIES_B = "#257de0", "#f47230"          # price_only / price_plus_events
MILESTONES = [("2020-03-12", "COVID crash"), ("2022-05-09", "LUNA collapse"), ("2022-11-08", "FTX collapse")]
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#ec4647", "#efefef", "#257de0"])

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "figure.dpi": 100,
                     "savefig.dpi": 200, "figure.facecolor": "white", "axes.facecolor": "white"})


def style_axes(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=8, length=3, color=AXIS)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=10, color=INK, fontweight="bold", pad=8)


def pct_formatter():
    return FuncFormatter(lambda value, _: f"{value * 100:g}%")


def load_daily():
    daily_df = pd.read_parquet(config.PARQUET_DIR / "daily_features")
    daily_df["date"] = pd.to_datetime(daily_df["date"])
    daily_df["coin"] = daily_df["symbol"].str.replace("USDT", "", regex=False)
    return daily_df.sort_values(["coin", "date"]).reset_index(drop=True)


def place_end_labels(ax, endpoints, min_gap_px=11):
    """endpoints: list of (label, x_value, y_value) at each line's last point; nudges labels apart vertically."""
    ax.figure.canvas.draw()
    endpoints = [(label, mdates.date2num(x) if isinstance(x, pd.Timestamp) else float(x), float(y))
                 for label, x, y in endpoints]
    pixel_items = sorted((ax.transData.transform((x, y))[1], x, label) for label, x, y in endpoints)
    last_px = -1e9
    for y_px, x_value, label in pixel_items:
        y_px = max(y_px, last_px + min_gap_px)
        last_px = y_px
        x_px = ax.transData.transform((x_value, ax.get_ylim()[0]))[0]
        _, y_data = ax.transData.inverted().transform((x_px, y_px))
        ax.annotate(label, (x_value, y_data), xytext=(4, 0), textcoords="offset points",
                    color=INK, fontsize=8, va="center", annotation_clip=False)


def figure_trends(daily_df, figures_dir):
    fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(7.4, 5.6), sharex=True,
                                            gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.1})
    end_points = []
    for coin in COIN_ORDER:
        coin_df = daily_df[daily_df["coin"] == coin].set_index("date")
        smoothed = coin_df["rv"].rolling(30, min_periods=15).mean()
        ax_top.plot(smoothed.index, smoothed.values, color=COIN_COLORS[coin], linewidth=1.5, label=coin)
        last_valid = smoothed.dropna()
        end_points.append((coin, last_valid.index[-1], last_valid.iloc[-1]))
    ax_top.set_yscale("log")
    ax_top.set_ylim(0.01, 0.25)
    ax_top.set_yticks([0.01, 0.02, 0.05, 0.1, 0.2])
    ax_top.yaxis.set_major_formatter(pct_formatter())
    ax_top.yaxis.set_minor_formatter(NullFormatter())
    ax_top.set_ylabel("Daily realized volatility (30-day mean)")
    ax_top.legend(frameon=False, ncol=4, loc="upper right", fontsize=8, labelcolor=INK)
    title(ax_top, "Daily realized volatility and crypto news coverage over time")

    market_events = (daily_df[daily_df["coin"] == "BTC"].set_index("date")["n_events"]
                     .rolling(30, min_periods=15).mean())
    ax_bottom.plot(market_events.index, market_events.values, color=INK_2, linewidth=1.5)
    ax_bottom.set_ylabel("GDELT articles / day\n(30-day mean)")
    for ax in (ax_top, ax_bottom):
        style_axes(ax)
        for date, _ in MILESTONES:
            ax.axvline(pd.Timestamp(date), color="#bdbdbd", linewidth=0.8, linestyle=(0, (2, 2)))
    for date, label in MILESTONES:
        ax_top.text(pd.Timestamp(date), 0.03, label, transform=ax_top.get_xaxis_transform(), rotation=90,
                    fontsize=7, color=INK_2, va="bottom", ha="right")
    place_end_labels(ax_top, end_points)
    fig.savefig(figures_dir / "fig1_trends.png", bbox_inches="tight")
    plt.close(fig)


def figure_distributions(daily_df, figures_dir, stats_lines):
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(7.4, 3.5), gridspec_kw={"wspace": 0.3})
    log_rv = np.log(daily_df["rv"])
    bins = np.linspace(log_rv.min(), log_rv.max(), 45)
    centers = np.exp((bins[:-1] + bins[1:]) / 2)
    for coin in COIN_ORDER:
        values = np.log(daily_df.loc[daily_df["coin"] == coin, "rv"])
        density, _ = np.histogram(values, bins=bins, density=True)
        ax_left.plot(centers, density, color=COIN_COLORS[coin], linewidth=1.5, label=coin)
    ax_left.set_xscale("log")
    ax_left.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2])
    ax_left.xaxis.set_major_formatter(pct_formatter())
    ax_left.xaxis.set_minor_formatter(NullFormatter())
    ax_left.set_xlabel("Daily realized volatility")
    ax_left.set_ylabel("Density (of log volatility)")
    ax_left.legend(frameon=False, fontsize=8, labelcolor=INK)
    title(ax_left, "Daily realized volatility")

    return_groups = [daily_df.loc[daily_df["coin"] == coin, "daily_return"].to_numpy() * 100 for coin in COIN_ORDER]
    boxes = ax_right.boxplot(return_groups, widths=0.5, patch_artist=True, showfliers=True,
                             flierprops={"marker": "o", "markersize": 2.5, "markeredgewidth": 0, "alpha": 0.55},
                             medianprops={"color": INK, "linewidth": 1.4}, whiskerprops={"color": NEUTRAL, "linewidth": 1},
                             capprops={"color": NEUTRAL, "linewidth": 1})
    for index, coin in enumerate(COIN_ORDER):
        boxes["boxes"][index].set(facecolor=COIN_COLORS[coin], alpha=0.35, edgecolor=COIN_COLORS[coin], linewidth=1.2)
        boxes["fliers"][index].set(markerfacecolor=COIN_COLORS[coin])
    ax_right.set_xticks(range(1, 5))
    ax_right.set_xticklabels(COIN_ORDER)
    ax_right.set_ylabel("Daily log return (%)")
    title(ax_right, "Daily returns and outlier days")
    style_axes(ax_left)
    style_axes(ax_right)
    fig.savefig(figures_dir / "fig2_distributions.png", bbox_inches="tight")
    plt.close(fig)

    stats_lines.append("Per coin: days, mean daily rv, annualized, return skew, excess kurtosis, |return|>3 sd days, IQR-rule outliers")
    for coin in COIN_ORDER:
        coin_df = daily_df[daily_df["coin"] == coin]
        returns = coin_df["daily_return"]
        iqr = returns.quantile(0.75) - returns.quantile(0.25)
        iqr_outliers = ((returns < returns.quantile(0.25) - 1.5 * iqr) | (returns > returns.quantile(0.75) + 1.5 * iqr)).sum()
        stats_lines.append(
            f"  {coin}: {len(coin_df)} days, mean rv {coin_df['rv'].mean():.4f}, annualized {coin_df['rv'].mean() * np.sqrt(365):.2f}, "
            f"skew {returns.skew():.2f}, excess kurtosis {returns.kurt():.2f}, "
            f">3sd {(returns.abs() > 3 * returns.std()).sum()}, IQR outliers {iqr_outliers}")


def figure_correlations(daily_df, figures_dir):
    columns = ["rv", "parkinson", "rv_mean_7", "rv_mean_30", "abs_return", "log_volume", "log_trades",
               "n_regulatory", "n_security_hack", "n_influencer", "n_events_3d", "rv_next"]
    labels = ["Realized vol", "Parkinson vol", "Vol 7d mean", "Vol 30d mean", "|Return|", "log Volume", "log Trades",
              "Regulatory", "Security/hack", "Influencer", "Articles 3d", "Next-day vol"]
        # average of within-coin correlations: pooling coins mixes volume units (coin-denominated) and price eras
    corr = np.mean([daily_df[daily_df["coin"] == coin][columns].corr(method="spearman").to_numpy() for coin in COIN_ORDER], axis=0)
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    image = ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    for row in range(len(labels)):
        for column in range(len(labels)):
            ax.text(column, row, f"{corr[row, column]:.2f}", ha="center", va="center", fontsize=6.5, color=INK)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.03)
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(colors=INK_2, labelsize=8, length=0)
    title(ax, "Spearman correlations (all coins pooled)")
    fig.savefig(figures_dir / "fig3_correlations.png", bbox_inches="tight")
    plt.close(fig)


def figure_lead_lag(daily_df, figures_dir, stats_lines):
    lags = list(range(-10, 11))

    def detrend(series):
        trend_removed = series - series.rolling(31, center=True, min_periods=15).mean()
        # both series are lower on weekends; without this, the shared weekly cycle creates spurious correlation
        return trend_removed - trend_removed.groupby(trend_removed.index.dayofweek).transform("mean")
    
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    end_points = []
    stats_lines.append("Lead-lag: corr(coverage on day t, volatility on day t+k), detrended; k<0 means volatility came earlier")
    for coin in COIN_ORDER:
        coin_df = daily_df[daily_df["coin"] == coin].set_index("date").asfreq("D")
        volatility = detrend(np.log(coin_df["rv"]))
        coverage = detrend(np.log1p(coin_df["n_events"]))
        correlations = pd.Series([coverage.corr(volatility.shift(-k)) for k in lags], index=lags)
        ax.plot(lags, correlations.values, color=COIN_COLORS[coin], linewidth=1.5, label=coin)
        end_points.append((coin, lags[-1], correlations.iloc[-1]))
        stats_lines.append(f"  {coin}: " + ", ".join(f"k={k}: {correlations[k]:+.2f}" for k in (-3, -2, -1, 0, 1, 2, 3))
                           + f" | peak at k={int(correlations.idxmax())}")
    ax.axhline(0, color=AXIS, linewidth=0.8)
    ax.axvline(0, color="#bdbdbd", linewidth=0.8, linestyle=(0, (2, 2)))
    ax.set_xlabel("k (days): volatility on day t+k vs coverage on day t\n"
                  "k < 0: volatility came BEFORE the coverage day    |    k > 0: volatility came AFTER")
    ax.set_ylabel("Correlation")
    ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=8, labelcolor=INK)
    style_axes(ax)
    title(ax, "Lead-lag between news coverage and volatility (detrended)")
    place_end_labels(ax, end_points)
    fig.savefig(figures_dir / "fig4_lead_lag.png", bbox_inches="tight")
    plt.close(fig)


def figure_model_results(figures_dir):
    metrics_df = pd.read_csv(config.RESULTS_DIR / "mllib_metrics.csv")
    models = [("linear", "Linear (ridge)"), ("random_forest", "Random forest"), ("gbt", "Gradient-boosted trees")]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for position, (model_key, _) in enumerate(models):
        price_only = metrics_df[(metrics_df["model"] == model_key) & (metrics_df["feature_set"] == "price_only")]["rmse"].iloc[0]
        with_events = metrics_df[(metrics_df["model"] == model_key) & (metrics_df["feature_set"] == "price_plus_events")]["rmse"].iloc[0]
        ax.plot([price_only, with_events], [position, position], color="#cfcfcf", linewidth=2, zorder=1)
        ax.scatter([price_only], [position], s=70, color=SERIES_A, edgecolor="white", linewidth=1.5, zorder=3,
                   label="Price features only" if position == 0 else None)
        ax.scatter([with_events], [position], s=70, color=SERIES_B, edgecolor="white", linewidth=1.5, zorder=3,
                   label="Price + event features" if position == 0 else None)
    baselines = metrics_df[metrics_df["model"].str.startswith("baseline")].set_index("model")["rmse"]
    ax.axvline(baselines["baseline_persistence"], color=INK_2, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(baselines["baseline_persistence"], -0.5, "'tomorrow = today' baseline ", fontsize=7.5, color=INK_2,
            va="top", ha="right")
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([label for _, label in models])
    ax.set_ylim(-0.75, len(models) - 0.3)
    ax.invert_yaxis()
    ax.set_xlabel("Test RMSE, log next-day volatility (lower is better)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8, labelcolor=INK)
    style_axes(ax, grid_axis="x")
    title(ax, "Test error by model, with and without event features")
    fig.savefig(figures_dir / "fig5_model_results.png", bbox_inches="tight")
    plt.close(fig)


def figure_predictions(figures_dir):
    predictions_df = pd.read_csv(config.RESULTS_DIR / "mllib_predictions.csv")
    predictions_df = predictions_df[(predictions_df["model"] == "linear") & (predictions_df["feature_set"] == "price_plus_events")]
    predictions_df["date"] = pd.to_datetime(predictions_df["date_str"]) + pd.Timedelta(days=1)   # day being predicted
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 5.0), sharex=True, gridspec_kw={"hspace": 0.18})
    for ax, coin in zip(axes, ["BTC", "SOL"]):
        coin_df = predictions_df[predictions_df["symbol"] == coin + "USDT"].sort_values("date")
        ax.plot(coin_df["date"], np.exp(coin_df["target_log_rv_next"]), color=NEUTRAL, linewidth=1.2, label="Actual")
        ax.plot(coin_df["date"], np.exp(coin_df["prediction"]), color=SERIES_A, linewidth=1.2, label="Predicted (linear + events)")
        ax.yaxis.set_major_formatter(pct_formatter())
        ax.set_ylabel(f"{coin} daily realized vol")
        style_axes(ax)
    axes[0].legend(frameon=False, ncol=2, loc="upper right", fontsize=8, labelcolor=INK)
    title(axes[0], "One-day-ahead forecast vs actual, test period")
    fig.savefig(figures_dir / "fig6_predictions.png", bbox_inches="tight")
    plt.close(fig)


def main():
    figures_dir = config.FIGURES_DIR
    figures_dir.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    daily_df = load_daily()
    stats_lines = [f"Daily table: {len(daily_df)} rows, {daily_df['date'].min().date()} -> {daily_df['date'].max().date()}"]
    figure_trends(daily_df, figures_dir)
    figure_distributions(daily_df, figures_dir, stats_lines)
    figure_correlations(daily_df, figures_dir)
    figure_lead_lag(daily_df, figures_dir, stats_lines)
    figure_model_results(figures_dir)
    figure_predictions(figures_dir)
    stats_text = "\n".join(stats_lines)
    print(stats_text)
    (config.RESULTS_DIR / "eda_stats.txt").write_text(stats_text, encoding="utf-8")
    print(f"\nFigures saved to {figures_dir}")


if __name__ == "__main__":
    main()