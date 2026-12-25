import pandas as pd

from data import FEATURE_COLUMNS, add_features
from model import forecast, train_model


def test_forecast_uses_previous_prediction_as_lag():
    class LagPlusOne:
        def predict(self, features):
            return features["lag1"].to_numpy() + 1

    days = pd.date_range("2020-01-01", periods=35, name="data")
    history = pd.DataFrame({"venda": range(35)}, index=days)
    predictions = forecast(LagPlusOne(), history, 3)
    assert predictions.index[0] == days[-1] + pd.Timedelta(days=1)
    assert predictions.tolist() == [35, 36, 37]
    assert len(history) == 35


def test_pipeline_automatically_keeps_only_forecast_features():
    dates = pd.date_range("2020-01-01", periods=60)
    history = pd.DataFrame({"venda": range(60), "preco": 10.0}, index=dates)
    features = add_features(history)
    pipeline = train_model(
        features, {"min_child_samples": 3},
        seed=42, max_trees=8, early_stop_days=7, patience=3,
    )
    preprocessor = pipeline.named_steps["preprocessor"]
    assert preprocessor.transform(features).columns.tolist() == FEATURE_COLUMNS

    day = features.iloc[[-1]]
    changed = day.assign(venda=1000, preco=1000)
    assert pipeline.predict(day)[0] == pipeline.predict(changed)[0]
