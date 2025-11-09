# demo/app.py
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
from src.model_predict import predict_lgbm, predict_lstm

app = FastAPI(title="Time-Series Forecast Demo")

class PredictRequest(BaseModel):
    history: List[float]
    horizon: Optional[int] = 1
    model: Optional[str] = "lgbm"  # or 'lstm'

class PredictResponse(BaseModel):
    predictions: List[float]

@app.get("/")
def root():
    return {"status": "ok", "note": "POST to /predict with JSON {history: [...], horizon: 7, model: 'lgbm'}"}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    # For this minimal demo we predict only one-step using the most recent features.
    if req.model == "lstm":
        try:
            p = predict_lstm(req.history, horizon=req.horizon)
        except Exception as e:
            return {"predictions": [], "error": str(e)}
    else:
        p = predict_lgbm(req.history, horizon=req.horizon)
    return {"predictions": [p]}
