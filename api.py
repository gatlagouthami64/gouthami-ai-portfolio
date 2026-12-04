from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODEL = Path(__file__).parent / "models" / "model.joblib"
app = FastAPI(title="ML Prediction API")
class Features(BaseModel):
    feature_0: float = 0
    feature_1: float = 0
    feature_2: float = 0
    feature_3: float = 0
    feature_4: float = 0
    feature_5: float = 0
    feature_6: float = 0
    feature_7: float = 0

@app.get("/health")
def health():
    return {"status": "ok", "model_exists": MODEL.exists()}

@app.post("/predict")
def predict(payload: Features):
    if not MODEL.exists():
        return {"error": "Train model first using python train.py"}
    model = joblib.load(MODEL)
    frame = pd.DataFrame([payload.model_dump()])
    prediction = int(model.predict(frame)[0])
    probabilities = model.predict_proba(frame)[0].tolist()
    return {"prediction": prediction, "probabilities": probabilities}
