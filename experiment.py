import logging
from functools import partial

import numpy as np
import pandas as pd

from calibration import run_bias_comparison
from data import add_features, load_data
from direct import run_direct_comparison
from estimation import save_results
from evaluate import evaluate_params, rmse, split_holdout, temporal_splits, weekly_baseline
from model import forecast, train_model
from search import run_search


LOGGER = logging.getLogger(__name__)

# подготовка данных, подбор настроек, обучение и проверку модели
def run_experiment(data_path, output_dir, config, *, compare_bias=False, compare_direct=False):
    horizon = config["horizon"]
    seed = config["seed"]
    model_options = dict(config["model"], seed=seed)
    search_options = config["search"]
    df = add_features(load_data(data_path))
    development, holdout = split_holdout(df, horizon)
    folds = list(temporal_splits(development, horizon, config["cv_splits"]))
    if len(folds[0][0]) <= model_options["early_stop_days"]:
        raise ValueError("The first fold has too little history for early stopping.")
    LOGGER.info(
        "Calendar: %d days (%d missing sales) | holdout: %s to %s",
        len(df), df["venda"].isna().sum(), holdout.index[0].date(), holdout.index[-1].date(),
    )
    score = partial(evaluate_params, folds=folds, model_options=model_options)
    prediction_table = holdout[["venda"]].rename(columns={"venda": "Actual"})
    metric_rows = []
    search_tables = []
    best_params = {}

    for method in ("DE", "Random"):
        params, trials = run_search(
            method, score, search_options["space"], budget=search_options["budget"],
            seed=seed, de_options=search_options["de"],
        )
        search_tables.append(trials)
        best_params[method] = params
        winner = trials.loc[trials["cv_rmse"].idxmin()]
        fitted = train_model(development, params, **model_options)
        prediction_table[method] = forecast(fitted, development, horizon)
        metric_rows.append({
            "method": method,
            "cv_rmse": winner["cv_rmse"],
            "test_rmse": rmse(holdout["venda"], prediction_table[method]),
            **{name: winner[name] for name in trials.columns if name.startswith("fold_")},
            **params,
            "test_model_trees": fitted.named_steps["lightgbm"].n_estimators_,
        })

    baseline = "Weekly baseline"
    prediction_table[baseline] = weekly_baseline(development, holdout.index)
    baseline_scores = [
        rmse(validation["venda"], weekly_baseline(train, validation.index))
        for train, validation in folds
    ]
    metric_rows.append({
        "method": baseline,
        "cv_rmse": float(np.mean(baseline_scores)),
        "test_rmse": rmse(holdout["venda"], prediction_table[baseline]),
        **{f"fold_{i}_rmse": value for i, value in enumerate(baseline_scores, start=1)},
    })
    metrics = pd.DataFrame(metric_rows)
    selected = min(metric_rows[:2], key=lambda row: row["cv_rmse"])["method"]
    final_model = train_model(df, best_params[selected], **model_options)
    future = forecast(final_model, df, horizon).to_frame().assign(method=selected)
    save_results(
        output_dir, metrics, pd.concat(search_tables, ignore_index=True), prediction_table, future
    )
    for row in metric_rows:
        LOGGER.info("%s | CV RMSE %.3f | test RMSE %.3f", row["method"], row["cv_rmse"], row["test_rmse"])
    final_tree_count = final_model.named_steps["lightgbm"].n_estimators_
    LOGGER.info("Final model selected by CV: %s | trees: %d", selected, final_tree_count)
    LOGGER.info("Results saved in %s", output_dir)
    if compare_bias:
        run_bias_comparison(
            output_dir / "bias_comparison", folds, best_params[selected], model_options,
            development, df, holdout["venda"], prediction_table[selected], future["prediction"],
        )
    if compare_direct:
        recursive_metrics = next(row for row in metric_rows if row["method"] == selected)
        test_predictions = prediction_table[["Actual", selected]].rename(columns={selected: "Recursive"})
        run_direct_comparison(
            output_dir / "direct_comparison", folds, best_params[selected], model_options,
            development, df, test_predictions, future["prediction"], recursive_metrics,
        )
