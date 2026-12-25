import pandas as pd

from data import add_features
from direct import direct_forecast, direct_training_rows


def test_direct_training_pairs_past_features_with_future_sales():
    dates = pd.date_range("2020-01-01", periods=10)
    history = pd.DataFrame({"venda": range(10)}, index=dates)
    rows = direct_training_rows(add_features(history), 3)
    third_day_rows = rows.loc[rows["horizon"] == 3]
    example = third_day_rows.loc["2020-01-06"]
    assert example["venda"] == 5
    assert example["lag1"] == 2  # История закрылась 3 января.
    assert third_day_rows.index.max() == dates[-1]


def test_direct_forecast_uses_one_history_and_one_predict_call():
    class Model:
        def __init__(self):
            self.calls = 0

        def predict(self, rows):
            self.calls += 1
            assert rows["lag1"].tolist() == [34, 34, 34]
            assert rows["horizon"].tolist() == [1, 2, 3]
            assert rows["day_of_week"].tolist() == rows.index.day_of_week.tolist()
            return rows["lag1"].to_numpy() + rows["horizon"].to_numpy()

    dates = pd.date_range("2020-01-01", periods=35)
    history = pd.DataFrame({"venda": range(35)}, index=dates)
    model = Model()
    predictions = direct_forecast(model, history, 3)
    assert model.calls == 1
    assert predictions.tolist() == [35, 36, 37]
    assert predictions.index[0] == dates[-1] + pd.Timedelta(days=1)
