
from fastapi import FastAPI
from pydantic import BaseModel

from model import predict

app = FastAPI(
    title="ML Prediction API",
    version="0.1.0"
)


class PredictionRequest(BaseModel):
    x: float


@app.get("/")
def root():
    return {"service": "ML Prediction API"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict_endpoint(request: PredictionRequest):
    result = predict(request.x)
    return {"prediction": result}
