"""
MLlib next-day volatility forecast (rubric item 4) with an events ablation.

Target : log of next calendar day's realized volatility (from 1-minute returns), per coin.
Split  : chronological, no shuffling.  train <= TRAIN_END, validation (hyperparameter choice) <= VAL_END,
         test afterwards. Final models are refit on train+validation before scoring the test period.
         Each model uses ONE hyperparameter setting shared by both feature sets (controlled ablation).
Models : Linear (ridge), RandomForest, GBT  x  feature sets {price_only, price_plus_events},
         plus two naive baselines (persistence, 7-day mean).
Output : outputs/results/mllib_metrics.csv, mllib_predictions.csv, mllib_event_effect.csv, mllib_summary.txt
"""

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

from src import config

DAILY_DIR = config.PARQUET_DIR / "daily_features"
TRAIN_END = "2020-12-31"
VAL_END = "2021-12-31"
WARMUP_DAYS = 30              # drop each coin's first 30 days (rolling 30-day window not yet full)
LABEL = "target_log_rv_next"
PRICE_FEATURES = ["log_rv", "log_park", "log_rv_mean_7", "log_rv_mean_30", "abs_return",
                  "daily_return", "log_volume", "log_trades", "is_weekend"]
EVENT_FEATURES = ["log_n_regulatory", "log_n_security_hack", "log_n_influencer", "log_events_3d"]
FEATURE_SETS = {"price_only": PRICE_FEATURES, "price_plus_events": PRICE_FEATURES + EVENT_FEATURES}
GRIDS = {
    "linear": [{"regParam": value} for value in (0.0, 0.01, 0.1)],
    "random_forest": [{"maxDepth": depth, "numTrees": 100} for depth in (4, 6)],
    "gbt": [{"maxDepth": depth, "maxIter": iters} for depth in (2, 3) for iters in (50, 100)],
}
BOOTSTRAP_RESAMPLES = 2000
BLOCK_DAYS = 7


def build_spark():
    return (
        SparkSession.builder.master("local[*]")
        .appName("train_mllib")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def load_model_table(spark):
    w = Window.partitionBy("symbol").orderBy("date")
    return (
        spark.read.parquet(str(DAILY_DIR))
        .withColumn("day_number", F.row_number().over(w))
        .filter(F.col("day_number") > WARMUP_DAYS)
        .filter(F.col(LABEL).isNotNull())
        .withColumn("log_rv", F.log("rv"))
        .withColumn("log_park", F.log("parkinson"))
        .withColumn("log_rv_mean_7", F.log("rv_mean_7"))
        .withColumn("log_rv_mean_30", F.log("rv_mean_30"))
        .withColumn("is_weekend", F.col("day_of_week").isin(1, 7).cast("double"))   # Spark: 1=Sun, 7=Sat
        .withColumn("log_n_regulatory", F.log1p("n_regulatory"))
        .withColumn("log_n_security_hack", F.log1p("n_security_hack"))
        .withColumn("log_n_influencer", F.log1p("n_influencer"))
        .withColumn("log_events_3d", F.log1p("n_events_3d"))
        .withColumn("date_str", F.date_format("date", "yyyy-MM-dd"))
        .cache()
    )


def make_pipeline(model_name, params, feature_cols):
    indexer = StringIndexer(inputCol="symbol", outputCol="symbol_index", handleInvalid="keep")
    encoder = OneHotEncoder(inputCol="symbol_index", outputCol="symbol_ohe", handleInvalid="keep")
    assembler = VectorAssembler(inputCols=feature_cols + ["symbol_ohe"], outputCol="features")
    if model_name == "linear":
        estimator = LinearRegression(labelCol=LABEL, featuresCol="features", elasticNetParam=0.0, **params)
    elif model_name == "random_forest":
        estimator = RandomForestRegressor(labelCol=LABEL, featuresCol="features", seed=config.RANDOM_SEED, **params)
    else:
        estimator = GBTRegressor(labelCol=LABEL, featuresCol="features", seed=config.RANDOM_SEED, **params)
    return Pipeline(stages=[indexer, encoder, assembler, estimator])


def score(predictions_df):
    scores = {}
    for metric in ("rmse", "mae", "r2"):
        scores[metric] = RegressionEvaluator(labelCol=LABEL, predictionCol="prediction", metricName=metric).evaluate(predictions_df)
    return scores


def block_bootstrap_mse_difference(loss_a, loss_b, dates):
    """Paired block bootstrap of mean(loss_a - loss_b), averaging over coins within each day first."""
    frame = pd.DataFrame({"date": dates, "diff": np.asarray(loss_a) - np.asarray(loss_b)})
    daily_diff = frame.groupby("date")["diff"].mean().sort_index().to_numpy()
    n_days = len(daily_diff)
    n_blocks = int(np.ceil(n_days / BLOCK_DAYS))
    rng = np.random.default_rng(config.RANDOM_SEED)
    means = np.empty(BOOTSTRAP_RESAMPLES)
    for draw in range(BOOTSTRAP_RESAMPLES):
        starts = rng.integers(0, max(n_days - BLOCK_DAYS + 1, 1), n_blocks)
        sample = np.concatenate([daily_diff[s:s + BLOCK_DAYS] for s in starts])[:n_days]
        means[draw] = sample.mean()
    return daily_diff.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def main():
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    spark = build_spark()
    spark.sparkContext.setLogLevel("ERROR")
    table_df = load_model_table(spark)

    train_df = table_df.filter(F.col("date") <= TRAIN_END)
    val_df = table_df.filter((F.col("date") > TRAIN_END) & (F.col("date") <= VAL_END))
    trainval_df = table_df.filter(F.col("date") <= VAL_END)
    test_df = table_df.filter(F.col("date") > VAL_END)
    sizes = {name: df.count() for name, df in [("train", train_df), ("validation", val_df), ("test", test_df)]}
    print("Rows:", sizes)

    metric_rows, prediction_frames, importance_lines = [], {}, []

    for baseline_name, column in [("baseline_persistence", "log_rv"), ("baseline_7day_mean", "log_rv_mean_7")]:
        baseline_df = test_df.withColumn("prediction", F.col(column))
        metric_rows.append({"model": baseline_name, "feature_set": "-", "best_params": "-", **score(baseline_df)})
        prediction_frames[(baseline_name, "-")] = baseline_df.select("symbol", "date_str", LABEL, "prediction").toPandas()

    for model_name, grid in GRIDS.items():
        # Controlled ablation: pick ONE hyperparameter setting per model (lowest summed validation RMSE across
        # both feature sets) so any difference between feature sets is not a tuning artifact.
        val_rmse = {}
        for param_index, params in enumerate(grid):
            for feature_set_name, feature_cols in FEATURE_SETS.items():
                val_pred = make_pipeline(model_name, params, feature_cols).fit(train_df).transform(val_df)
                val_rmse[(param_index, feature_set_name)] = score(val_pred)["rmse"]
        best_index = min(range(len(grid)), key=lambda i: sum(val_rmse[(i, name)] for name in FEATURE_SETS))
        best_params = grid[best_index]

        for feature_set_name, feature_cols in FEATURE_SETS.items():
            final_model = make_pipeline(model_name, best_params, feature_cols).fit(trainval_df)
            test_pred = final_model.transform(test_df)
            metric_rows.append({"model": model_name, "feature_set": feature_set_name,
                                "best_params": str(best_params),
                                "val_rmse": val_rmse[(best_index, feature_set_name)], **score(test_pred)})
            prediction_frames[(model_name, feature_set_name)] = (
                test_pred.select("symbol", "date_str", LABEL, "prediction").toPandas())
            print(f"  done: {model_name} / {feature_set_name}")
            if model_name == "gbt" and feature_set_name == "price_plus_events":
                n_symbols = len(final_model.stages[0].labels) + 1
                names = feature_cols + [f"symbol_{i}" for i in range(n_symbols)]
                importances = final_model.stages[-1].featureImportances.toArray()
                for name, value in sorted(zip(names, importances), key=lambda pair: -pair[1])[:8]:
                    importance_lines.append(f"  {name}: {value:.3f}")

    metrics_pdf = pd.DataFrame(metric_rows)
    metrics_pdf.to_csv(config.RESULTS_DIR / "mllib_metrics.csv", index=False)

    all_predictions = []
    for (model_name, feature_set_name), frame in prediction_frames.items():
        all_predictions.append(frame.assign(model=model_name, feature_set=feature_set_name))
    pd.concat(all_predictions).to_csv(config.RESULTS_DIR / "mllib_predictions.csv", index=False)

    effect_rows = []
    for model_name in GRIDS:
        a = prediction_frames[(model_name, "price_only")].sort_values(["date_str", "symbol"]).reset_index(drop=True)
        b = prediction_frames[(model_name, "price_plus_events")].sort_values(["date_str", "symbol"]).reset_index(drop=True)
        loss_a = (a[LABEL] - a["prediction"]) ** 2
        loss_b = (b[LABEL] - b["prediction"]) ** 2
        mean_diff, low, high = block_bootstrap_mse_difference(loss_a, loss_b, a["date_str"])
        effect_rows.append({"model": model_name, "mse_price_only_minus_with_events": mean_diff,
                            "ci95_low": low, "ci95_high": high,
                            "events_help_significantly": bool(low > 0)})
    effect_pdf = pd.DataFrame(effect_rows)
    effect_pdf.to_csv(config.RESULTS_DIR / "mllib_event_effect.csv", index=False)

    best_frame = prediction_frames[("gbt", "price_plus_events")]
    per_symbol = (best_frame.assign(se=(best_frame[LABEL] - best_frame["prediction"]) ** 2)
                  .groupby("symbol")["se"].mean().pow(0.5).round(4))

    pd.set_option("display.width", 200)
    summary = "\n".join([
        f"Split: train <= {TRAIN_END}, validation <= {VAL_END}, test after. Rows: {sizes}",
        "", "Test-set metrics (log next-day realized volatility):",
        metrics_pdf[["model", "feature_set", "rmse", "mae", "r2", "best_params"]].round(4).to_string(index=False),
        "", "Do event features help? (positive = lower squared error with events; block bootstrap 95% CI)",
        effect_pdf.round(5).to_string(index=False),
        "", "GBT price_plus_events: test RMSE by coin", per_symbol.to_string(),
        "", "GBT price_plus_events top feature importances:", *importance_lines,
    ])
    print("\n" + summary)
    (config.RESULTS_DIR / "mllib_summary.txt").write_text(summary, encoding="utf-8")
    spark.stop()


if __name__ == "__main__":
    main()