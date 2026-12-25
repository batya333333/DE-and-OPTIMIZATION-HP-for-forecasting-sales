import logging

import pandas as pd

from evaluate import rmse
from model import forecast, train_model


LOGGER = logging.getLogger(__name__)
WINDOWS = (28, 56, 84)
WEEKDAY_WEIGHTS = (0.25, 0.50, 0.75, 1.0)


def weekday_reference(sales, dates):
    """Сопоставить каждой будущей дате средние продажи за её день недели."""
    sales_by_weekday = sales.groupby(sales.index.day_of_week).mean()
    forecast_weekdays = dates.day_of_week
    weekday_values = sales_by_weekday.reindex(forecast_weekdays)
    weekday_values = weekday_values.fillna(sales.mean())
    return pd.Series(weekday_values.to_numpy(), index=dates, name="weekday_reference")


def adjust_forecast(prediction, sales, window, weekday_weight):
    """Смешать прогноз LightGBM со средним по дням недели."""
    recent_sales = sales.tail(window)
    if recent_sales.count() == 0:
        recent_sales = sales

    weekday_prediction = weekday_reference(recent_sales, prediction.index)
    lightgbm_weight = 1 - weekday_weight
    return lightgbm_weight * prediction + weekday_weight * weekday_prediction


def select_calibrations(folds, params, model_options):
    """Подобрать окно и вес среднего по RMSE временной кросс-валидации."""
    validation_forecasts = []
    original_scores = []

    # Обучаем LightGBM один раз на каждом временном разбиении.
    for history, validation in folds:
        model = train_model(history, params, **model_options)
        prediction = forecast(model, history, len(validation))
        actual_sales = validation["venda"]
        validation_forecasts.append((prediction, history["venda"], actual_sales))
        original_scores.append(rmse(actual_sales, prediction))

    # Для каждой комбинации используем те же готовые прогнозы LightGBM.
    candidates = []
    for window in WINDOWS:
        for weekday_weight in WEEKDAY_WEIGHTS:
            fold_scores = []
            for prediction, past_sales, actual_sales in validation_forecasts:
                adjusted = adjust_forecast(prediction, past_sales, window, weekday_weight)
                fold_scores.append(rmse(actual_sales, adjusted))

            candidate = {
                "family": "Weekday mean" if weekday_weight == 1 else "Blended",
                "window": window,
                "weight": weekday_weight,
                "cv_rmse": sum(fold_scores) / len(fold_scores),
            }
            for fold_number, score in enumerate(fold_scores, start=1):
                candidate[f"fold_{fold_number}_rmse"] = score
            candidates.append(candidate)

    candidate_table = pd.DataFrame(candidates)
    ranked = candidate_table.sort_values("cv_rmse", kind="stable")
    # После сортировки первая строка каждой группы содержит её лучшую RMSE.
    best_per_family = ranked.drop_duplicates("family")
    selected = best_per_family.set_index("family")
    original_cv_rmse = sum(original_scores) / len(original_scores)
    return selected, ranked, original_cv_rmse


def summarize_test_predictions(test_predictions, cv_scores):
    """Посчитать дневную RMSE и отклонение суммарных продаж."""
    actual_sales = test_predictions["Actual"]
    known_sales = actual_sales.notna()
    actual_total = actual_sales.sum()
    rows = []

    for method, cv_score in cv_scores.items():
        prediction = test_predictions[method]
        predicted_on_known_days = prediction[known_sales]
        forecast_total = predicted_on_known_days.sum()
        underpredicted_days = (predicted_on_known_days < actual_sales[known_sales]).sum()
        total_error_percent = 100 * (forecast_total / actual_total - 1) if actual_total else None

        rows.append({
            "method": method,
            "cv_rmse": cv_score,
            "test_rmse": rmse(actual_sales, prediction),
            "actual_total": actual_total,
            "forecast_total": forecast_total,
            "total_error_percent": total_error_percent,
            "underpredicted_days": int(underpredicted_days),
            "observed_days": int(known_sales.sum()),
        })

    return pd.DataFrame(rows)


def run_bias_comparison(
    output_dir, folds, params, model_options, development, full_data, actual, raw_test, raw_future
):
    from estimation import save_bias_comparison

    selected, ranked, original_cv_rmse = select_calibrations(folds, params, model_options)

    test_predictions = pd.DataFrame({"Actual": actual, "Original LightGBM": raw_test})
    future_predictions = pd.DataFrame({"Original LightGBM": raw_future})
    cv_scores = {"Original LightGBM": original_cv_rmse}
    sales_before_test = development["venda"]
    all_sales = full_data["venda"]

    for method, row in selected.iterrows():
        window = int(row["window"])
        weekday_weight = row["weight"]
        test_predictions[method] = adjust_forecast(raw_test, sales_before_test, window, weekday_weight)
        future_predictions[method] = adjust_forecast(raw_future, all_sales, window, weekday_weight)
        cv_scores[method] = row["cv_rmse"]
        LOGGER.info("Bias comparison %s: window %d, weekday weight %.2f", method, window, weekday_weight)

    metrics = summarize_test_predictions(test_predictions, cv_scores)
    save_bias_comparison(output_dir, metrics, ranked, test_predictions, future_predictions)
    for row in metrics.itertuples():
        LOGGER.info(
            "%s | CV RMSE %.3f | test RMSE %.3f | total forecast %.1f, actual %.1f",
            row.method, row.cv_rmse, row.test_rmse, row.forecast_total, row.actual_total,
        )
