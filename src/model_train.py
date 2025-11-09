# src/model_train.py
import argparse
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
import lightgbm as lgb

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping

from src.data_preprocessing import load_data, prepare_supervised, create_features
from src.utils import evaluate
from src.config import MODEL_NAME_LGB, MODEL_NAME_LSTM, RANDOM_STATE

def train_lightgbm(X_train, y_train, X_val=None, y_val=None):
    lgb_train = lgb.Dataset(X_train, label=y_train)
    params = {
        "objective": "regression",
        "metric": "rmse",
        "verbosity": -1,
        "seed": RANDOM_STATE
    }
    model = lgb.train(params, lgb_train, num_boost_round=100)
    return model

def train_lstm(X_train, y_train, epochs=50, batch_size=8):
    # reshape for LSTM: (samples, timesteps=1, features)
    X = X_train.values.reshape((X_train.shape[0], 1, X_train.shape[1]))
    model = Sequential()
    model.add(LSTM(32, input_shape=(X.shape[1], X.shape[2])))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    es = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)
    model.fit(X, y_train.values, epochs=epochs, batch_size=batch_size, verbose=0, callbacks=[es])
    return model

def train_all(data_path: str, out_dir: str = "models/"):
    os.makedirs(out_dir, exist_ok=True)
    df = load_data(data_path)
    X_train, X_test, y_train, y_test = prepare_supervised(df, test_size_days=7)
    print("Train shape:", X_train.shape, "Test shape:", X_test.shape)

    # LightGBM
    print("Training LightGBM...")
    lgbm_model = train_lightgbm(X_train, y_train)
    # save
    lgbm_path = os.path.join(out_dir, "lightgbm_model.joblib")
    joblib.dump(lgbm_model, lgbm_path)
    print("Saved LightGBM to", lgbm_path)

    # Evaluate LGBM
    y_pred = lgbm_model.predict(X_test)
    print("LGBM eval:", evaluate(y_test, y_pred))

    # RandomForest (small example)
    print("Training RandomForest...")
    from sklearn.ensemble import RandomForestRegressor
    rf = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)
    rf.fit(X_train, y_train)
    joblib.dump(rf, os.path.join(out_dir, "rf_model.joblib"))
    print("Saved RF model")

    # LSTM
    try:
        print("Training LSTM (this may take longer)...")
        lstm = train_lstm(X_train, y_train, epochs=50)
        lstm.save(os.path.join(out_dir, "lstm_model.h5"))
        # Evaluate LSTM
        X_test_lstm = X_test.values.reshape((X_test.shape[0], 1, X_test.shape[1]))
        y_pred_lstm = lstm.predict(X_test_lstm).flatten()
        print("LSTM eval:", evaluate(y_test, y_pred_lstm))
    except Exception as e:
        print("LSTM training skipped or failed:", e)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/sample.csv")
    parser.add_argument("--out_dir", type=str, default="models/")
    args = parser.parse_args()
    train_all(args.data, args.out_dir)
