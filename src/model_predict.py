# src/model_predict.py
import os
import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

from src.data_preprocessing import create_features, load_data
from src.config import MODEL_NAME_LGB, MODEL_NAME_LSTM

def load_lgbm(path="models/lightgbm_model.joblib"):
    return joblib.load(path)

def load_lstm(path="models/lstm_model.h5"):
    return load_model(path)

def predict_lgbm(history_series, horizon=7):
    """
    history_series: list or 1D-array of most recent daily targets (length >= max lag/window).
    We will construct simple features using last values.
    """
    # Build a simple DataFrame with date index for feature creation
    # Use last date as today in index, then produce last row features
    last_date = pd.Timestamp.today().normalize()
    idx = pd.date_range(end=last_date, periods=len(history_series))
    df = pd.DataFrame({"sales": history_series}, index=idx)
    X = create_features(df)
    X_latest = X.iloc[-1:].drop(columns=["sales"], errors='ignore')
    model = load_lgbm()
    pred = model.predict(X_latest)[0]
    return float(pred)

def predict_lstm(history_series, horizon=7):
    model_path = "models/lstm_model.h5"
    if not os.path.exists(model_path):
        raise FileNotFoundError("LSTM model not found.")
    model = load_lstm(model_path)
    last_date = pd.Timestamp.today().normalize()
    idx = pd.date_range(end=last_date, periods=len(history_series))
    df = pd.DataFrame({"sales": history_series}, index=idx)
    X = create_features(df)
    X_latest = X.iloc[-1:].drop(columns=["sales"], errors='ignore')
    X_arr = X_latest.values.reshape((1, 1, X_latest.shape[1]))
    pred = model.predict(X_arr).flatten()[0]
    return float(pred)
