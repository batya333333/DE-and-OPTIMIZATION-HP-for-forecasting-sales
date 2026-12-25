import pandas as pd


FEATURE_COLUMNS = [
    "lag1",
    "lag7",
    "lag14",
    "rolling_mean_7",
    "rolling_mean_28",
    "day_of_week",
]


def load_data(path):
    df = pd.read_csv(path, parse_dates=["data"])
    df = df.set_index("data").sort_index() #сделал data индексом и отсортировал
    return df.asfreq("D") #метод добавит строки за пропущенные дни с NaN в venda

def add_features(df):
    df = df.copy()
    df['lag1'] = df['venda'].shift(1)
    df['lag7'] = df['venda'].shift(7)
    df['lag14'] = df['venda'].shift(14)
    df["rolling_mean_7"] = df["venda"].shift(1).rolling(7).mean()
    # добавляю rolling_mean_28 для того, чтобы модель лучше ориентировалась в среднем за определенные 28 дней
    df["rolling_mean_28"] = df["venda"].shift(1).rolling(28).mean()
    df['day_of_week'] = df.index.day_of_week
    return df
