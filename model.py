import pandas as pd
from lightgbm import LGBMRegressor, early_stopping
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from data import FEATURE_COLUMNS, add_features


def train_model(train_df, params, *, seed, max_trees, early_stop_days, patience):
    """Choose the tree count on recent history, then fit on all available history."""
    if not 0 < early_stop_days < len(train_df):
        raise ValueError("Early-stopping window must leave a separate training period.")

    fit_df = train_df.iloc[:-early_stop_days]
    stop_df = train_df.iloc[-early_stop_days:]
    return fit_lightgbm(
        fit_df, stop_df, train_df, FEATURE_COLUMNS, params,
        seed=seed, max_trees=max_trees, patience=patience,
    )


def fit_lightgbm(fit_df, stop_df, train_df, feature_columns, params, *, seed, max_trees, patience):
    """Выбрать число деревьев и переобучить общий pipeline на всей истории."""
    fit_df = fit_df.dropna(subset=["venda"])
    stop_df = stop_df.dropna(subset=["venda"])
    if fit_df.empty or stop_df.empty:
        raise ValueError("Training and early stopping both need observed sales.")

    preprocessor = ColumnTransformer(
        [("sales_features", "passthrough", feature_columns)],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    # LightGBM оценивает early stopping на уже подготовленной таблице.
    X_fit = preprocessor.fit_transform(fit_df)
    X_stop = preprocessor.transform(stop_df)
    options = dict(params, random_state=seed, n_jobs=1, verbosity=-1)
    trial = LGBMRegressor(n_estimators=max_trees, metric="rmse", **options)
    trial.fit(
        X_fit,
        fit_df["venda"],
        eval_X=X_stop,
        eval_y=stop_df["venda"],
        callbacks=[early_stopping(patience, verbose=False)],
    )

    observed = train_df.dropna(subset=["venda"])
    model = LGBMRegressor(n_estimators=trial.best_iteration_, **options)
    pipeline = Pipeline([("preprocessor", preprocessor), ("lightgbm", model)])
    return pipeline.fit(observed, observed["venda"])


def forecast(model, history_df, horizon):
    """Predict recursively using observations available at the forecast origin."""
    if history_df.empty or horizon < 1:
        raise ValueError("Forecasting needs history and a positive horizon.")

    dates = pd.date_range(
        history_df.index[-1] + pd.Timedelta(days=1),
        periods=horizon,
        freq="D",
        name=history_df.index.name,
    )
    history = history_df[["venda"]].tail(28)
    history = history.reindex(history.index.append(dates))
    for day in dates:
        day_table = add_features(history.loc[:day]).loc[[day]]
        prediction = float(model.predict(day_table)[0])
        history.loc[day, "venda"] = max(prediction, 0.0)
    return history.loc[dates, "venda"].rename("prediction")
