import pandas as pd
import pytest

from calibration import adjust_forecast, weekday_reference


def test_weekday_reference_uses_matching_weekdays_from_history():
    history = pd.Series(
        [10, 20, 30, 40, 50, 60, 70] * 2,
        index=pd.date_range("2020-01-06", periods=14),
    )
    dates = pd.date_range("2020-01-20", periods=7)
    forecast = pd.Series(100.0, index=dates)
    assert weekday_reference(history, dates).tolist() == [10, 20, 30, 40, 50, 60, 70]
    corrected = adjust_forecast(forecast, history, 14, 0.75)
    assert corrected.iloc[0] == pytest.approx(32.5)
    assert corrected.iloc[-1] == pytest.approx(77.5)
    assert forecast.iloc[0] == 100


def test_weekday_reference_handles_a_weekday_with_missing_sales():
    history = pd.Series(
        [float("nan"), 20, 30, 40, 50, 60, 70],
        index=pd.date_range("2020-01-06", periods=7),
    )
    prediction = weekday_reference(history, pd.date_range("2020-01-13", periods=7))
    assert prediction.iloc[0] == pytest.approx(45)
    assert prediction.iloc[1] == pytest.approx(20)
