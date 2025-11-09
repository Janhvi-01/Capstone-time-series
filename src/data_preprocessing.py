# src/data_preprocessing.py
import pandas as pd
import numpy as np
from typing import List

def load_data(path: str, date_col: str = "date", parse_dates=True) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=[date_col])
    df = df.sort_values(date_col).set_index(date_col)
    # ensure daily frequency (fill missing days)
    df = df.asfreq('D')
    return df

def create_features(df: pd.DataFrame,
                    target_col: str = "sales",
                    lags: List[int] = [1,7,14],
                    windows: List[int] = [7,14]) -> pd.DataFrame:
    """Return DataFrame with features and target (drop NaNs created by shifting)."""
    X = df.copy()
    for lag in lags:
        X[f"lag_{lag}"] = X[target_col].shift(lag)
    for w in windows:
        X[f"roll_mean_{w}"] = X[target_col].shift(1).rolling(window=w, min_periods=1).mean()
        X[f"roll_std_{w}"] = X[target_col].shift(1).rolling(window=w, min_periods=1).std().fillna(0)
    # date parts
    X['dayofweek'] = X.index.dayofweek
    X['day'] = X.index.day
    X['month'] = X.index.month
    # fill small NA values for demo (in real projects be careful)
    X = X.fillna(method='ffill').fillna(method='bfill')
    return X

def prepare_supervised(df: pd.DataFrame, target_col: str = "sales", test_size_days: int = 7):
    """
    Produce X_train, X_test, y_train, y_test using last `test_size_days` as test.
    """
    X = create_features(df, target_col=target_col)
    # Drop rows where target is NaN
    X = X.dropna(subset=[target_col])
    y = X[target_col]
    X = X.drop(columns=[target_col])
    if test_size_days >= 1:
        X_train = X.iloc[:-test_size_days]
        X_test = X.iloc[-test_size_days:]
        y_train = y.iloc[:-test_size_days]
        y_test = y.iloc[-test_size_days:]
    else:
        raise ValueError("test_size_days must be >= 1")
    return X_train, X_test, y_train, y_test
