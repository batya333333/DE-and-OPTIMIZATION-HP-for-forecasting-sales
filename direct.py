import logging

import pandas as pd

from data import FEATURE_COLUMNS, add_features
from evaluate import rmse
from model import fit_lightgbm


LOGGER = logging.getLogger(__name__)
HISTORY_COLUMNS = [column for column in FEATURE_COLUMNS if column != "day_of_week"]
DIRECT_COLUMNS = [*HISTORY_COLUMNS, "day_of_week", "horizon"]


def direct_training_rows(history, horizon):
    """Каждая строка описывает историю и продажи через заданное число дней."""
    examples = []
    for step in range(1, horizon + 1):
        rows = history[HISTORY_COLUMNS].copy()
        # Индекс исходной строки — первый день после даты прогноза.
        rows["venda"] = history["venda"].shift(1 - step)
        rows.index = history.index + pd.Timedelta(days=step - 1)
        rows["day_of_week"] = rows.index.day_of_week
        rows["horizon"] = step
        examples.append(rows.dropna(subset=["venda"]))
    return pd.concat(examples)


def direct_inputs(history, horizon):
    """Дни прогноза получают одинаковую историю и разные календарные признаки."""
    if history.empty or horizon < 1:
        raise ValueError("Forecasting needs history and a positive horizon.")
    tomorrow = history.index[-1] + pd.Timedelta(days=1)
    forecast_dates = pd.date_range(tomorrow, periods=horizon, freq="D", name=history.index.name)

    sales = history[["venda"]].tail(28)
    sales = sales.reindex(sales.index.append(forecast_dates[:1]))
    past_features = add_features(sales).loc[tomorrow, HISTORY_COLUMNS]

    inputs = pd.DataFrame(past_features.to_dict(), index=forecast_dates)
    inputs["day_of_week"] = forecast_dates.day_of_week
    inputs["horizon"] = range(1, horizon + 1)
    return inputs


def train_direct(history, horizon, params, *, seed, max_trees, early_stop_days, patience):
    if not 0 < early_stop_days < len(history):
        raise ValueError("Early-stopping window must leave a separate training period.")
    fit_history = history.iloc[:-early_stop_days]
    stop_history = history.iloc[-early_stop_days:]

    # Для early stopping тоже прогнозируем из одной точки в прошлом.
    stop_rows = direct_inputs(fit_history, min(horizon, len(stop_history)))
    stop_rows["venda"] = stop_history["venda"].reindex(stop_rows.index)
    return fit_lightgbm(
        direct_training_rows(fit_history, horizon),
        stop_rows,
        direct_training_rows(history, horizon),
        DIRECT_COLUMNS,
        params,
        seed=seed,
        max_trees=max_trees,
        patience=patience,
    )


def direct_forecast(model, history, horizon):
    rows = direct_inputs(history, horizon)
    predictions = model.predict(rows)
    return pd.Series(predictions, index=rows.index, name="Direct").clip(lower=0)


def run_direct_comparison(
    output_dir, folds, params, model_options, development, full_history,
    test_predictions, recursive_future, recursive_metrics,
):
    horizon = len(test_predictions)
    scores = []
    for history, validation in folds:
        model = train_direct(history, horizon, params, **model_options)
        prediction = direct_forecast(model, history, horizon)
        scores.append(rmse(validation["venda"], prediction))

    test_model = train_direct(development, horizon, params, **model_options)
    direct_test = direct_forecast(test_model, development, horizon)
    test_predictions = test_predictions.assign(Direct=direct_test)
    final_model = train_direct(full_history, horizon, params, **model_options)
    direct_future = direct_forecast(final_model, full_history, horizon)

    score_columns = ["cv_rmse", "test_rmse", *[f"fold_{i}_rmse" for i in range(1, len(folds) + 1)]]
    metrics = pd.DataFrame([
        {"method": "Recursive", **{column: recursive_metrics[column] for column in score_columns}},
        {
            "method": "Direct",
            "cv_rmse": sum(scores) / len(scores),
            "test_rmse": rmse(test_predictions["Actual"], direct_test),
            **{f"fold_{i}_rmse": score for i, score in enumerate(scores, start=1)},
        },
    ])
    known_sales = test_predictions["Actual"].notna()
    totals = test_predictions.loc[known_sales].sum()
    metrics["actual_total"] = totals["Actual"]
    metrics["forecast_total"] = metrics["method"].map(totals)

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    test_predictions.to_csv(output_dir / "test_predictions.csv")
    pd.DataFrame({"Recursive": recursive_future, "Direct": direct_future}).to_csv(output_dir / "forecast.csv")
    for row in metrics.itertuples():
        LOGGER.info(
            "%s horizon forecast | CV RMSE %.3f | test RMSE %.3f | total %.1f (actual %.1f)",
            row.method, row.cv_rmse, row.test_rmse, row.forecast_total, row.actual_total,
        )
