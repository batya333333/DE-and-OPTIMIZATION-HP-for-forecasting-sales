import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error

from model import forecast, train_model


def split_holdout(df, horizon):
    """Reserve the last horizon days of the daily calendar for testing."""
    if not 0 < horizon < len(df):
        raise ValueError("horizon must leave at least one day for training and one for testing")
    return df.iloc[:-horizon], df.iloc[-horizon:]


def temporal_splits(df, horizon, n_splits):
    """Expanding training periods followed by consecutive validation windows."""
    if horizon < 1 or n_splits < 1 or horizon * n_splits >= len(df):
        raise ValueError("Not enough days for the requested validation windows.")
    first_start = len(df) - horizon * n_splits
    for start in range(first_start, len(df), horizon):
        yield df.iloc[:start], df.iloc[start:start + horizon]


def rmse(actual, prediction):
    if not actual.index.equals(prediction.index):
        raise ValueError("Actual and forecast dates must be identical.")
    known = actual.notna()
    if not known.any():
        raise ValueError("RMSE requires at least one observed day.")
    return float(root_mean_squared_error(actual[known], prediction[known]))


def evaluate_params(params, folds, model_options):
    scores = []
    for train_df, validation_df in folds:
        model = train_model(train_df, params, **model_options)
        prediction = forecast(model, train_df, len(validation_df))
        scores.append(rmse(validation_df["venda"], prediction))
    return scores


def weekly_baseline(train_df, forecast_dates):
    """Repeat the most recent value observed for each upcoming weekday."""
    sales = train_df["venda"]
    last_week = sales.iloc[-7:]
    slots = last_week.groupby(last_week.index.day_of_week).last()
    by_day = slots.reindex(forecast_dates.day_of_week).fillna(sales.median())
    return pd.Series(np.asarray(by_day), index=forecast_dates, name="prediction")
