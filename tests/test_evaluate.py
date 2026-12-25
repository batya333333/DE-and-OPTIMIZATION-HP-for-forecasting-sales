import pandas as pd
import pytest

from evaluate import rmse, split_holdout, temporal_splits, weekly_baseline


def test_temporal_folds_expand_and_exclude_the_holdout():
    df = pd.DataFrame(index=pd.date_range("2020-01-01", periods=50))
    development, holdout = split_holdout(df, 7)
    folds = list(temporal_splits(development, 7, 3))
    assert [len(train) for train, _ in folds] == [22, 29, 36]
    assert all(len(validation) == 7 for _, validation in folds)
    assert all(train.index[-1] + pd.Timedelta(days=1) == val.index[0] for train, val in folds)
    assert folds[-1][1].index[-1] < holdout.index[0]


def test_rmse_skips_unknown_actuals_and_keeps_real_zero():
    actual = pd.Series([0, float("nan"), 4])
    prediction = pd.Series([2, 999, 4])
    assert rmse(actual, prediction) == pytest.approx(2 ** 0.5)
    with pytest.raises(ValueError, match="dates"):
        rmse(actual, prediction.iloc[::-1])


def test_weekly_baseline_repeats_a_week():
    dates = pd.date_range("2020-01-01", periods=21)
    sales = pd.DataFrame({"venda": range(7)}, index=dates[:7])
    predicted = weekly_baseline(sales, dates[7:])
    assert predicted.tolist() == list(range(7)) * 2
