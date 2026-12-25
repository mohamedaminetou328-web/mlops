
import os
import mlflow

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Configuration MLflow
TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://localhost:5000"
)

MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "BreastCancerClassifier"
)

MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")

# Initialisation
app = FastAPI(title="Breast Cancer Inference API")

mlflow.set_tracking_uri(TRACKING_URI)

model = None


# Structure des données reçues
class PredictionRequest(BaseModel):
    features: list[float] = Field(
        ...,
        min_length=30,
        max_length=30
    )


# Chargement du modèle
@app.on_event("startup")
def load_model():
    global model

    try:
        uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
        model = mlflow.pyfunc.load_model(uri)
        print("Model loaded successfully!")

    except Exception as exc:
        raise RuntimeError(f"Model loading failed: {exc}")


# Page d'accueil
@app.get("/")
def home():
    return {"message": "ML API is running"}


# Vérification de disponibilité
@app.get("/health")
def health():
    if model is None:
        raise HTTPException(503, "Model not loaded")

    return {"status": "healthy"}


# Endpoint de prédiction
@app.post("/predict")
def predict(request: PredictionRequest):

    if model is None:
        raise HTTPException(503, "Model unavailable")

    try:
        prediction = int(
            model.predict([request.features])[0]
        )

        probabilities = model.predict_proba(
            [request.features]
        )[0]

        probability = float(max(probabilities))

        label = "malignant" if prediction == 0 else "benign"

        return {
            "prediction": prediction,
            "label": label,
            "probability": probability
        }

    except Exception as exc:
        raise HTTPException(500, str(exc))
