from fastapi import FastAPI
import pandas as pd
import uvicorn

from app.schemas import CustomerInput
from app.model import pipeline, threshold

app = FastAPI(title="Telco Customer Churn Prediction API")

@app.get("/")
def root():
    return {"message": "Churn Prediction API is running"}


@app.post("/predict")
def predict(data: CustomerInput):
    
    df = pd.DataFrame([data.model_dump()])

    proba = pipeline.predict_proba(df)[:, 1]
    pred = (proba >= threshold).astype(int)

    return {
        "churn_probability": float(proba[0]),
        "prediction": int(pred[0])
    }

