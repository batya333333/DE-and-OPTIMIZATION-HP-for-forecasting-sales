import pandas as pd

from data import FEATURE_COLUMNS, add_features, load_data


def test_daily_calendar_makes_lag_calendar_based(tmp_path):
    csv = tmp_path / "sales.csv"
    csv.write_text("data,venda\n2014-01-03,7\n2014-01-01,0\n2014-01-04,8\n")
    features = add_features(load_data(csv))
    assert len(features) == 4
    assert features.loc["2014-01-01", "venda"] == 0
    assert features.loc["2014-01-02", "lag1"] == 0
    assert pd.isna(features.loc["2014-01-03", "lag1"])
    assert features.loc["2014-01-04", "lag1"] == 7


def test_features_use_only_observations_before_the_day():
    df = pd.DataFrame({"venda": range(40)}, index=pd.date_range("2020-01-01", periods=40))
    features = add_features(df)
    last = features.iloc[-1]
    assert list(features.columns[1:]) == FEATURE_COLUMNS
    assert list(last[["lag1", "lag7", "lag14"]]) == [38, 32, 25]
    assert last["rolling_mean_7"] == 35
    assert last["rolling_mean_28"] == 24.5
