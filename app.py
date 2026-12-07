from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model


# ==========================================
# 1. MODEL CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model.joblib"
SCALER_PATH = BASE_DIR / "scaler.joblib"


# ==========================================
# 2. FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Churn Prediction API",
    description="API for predicting bank customer churn",
    version="1.0.0"
)


# ==========================================
# 3. LOAD MODEL AND SCALER
# ==========================================

try:
    model = load_model(str(MODEL_PATH))
    scaler = joblib.load(str(SCALER_PATH))

    print("Model and scaler loaded successfully")

except Exception as e:
    raise RuntimeError(f"Error loading model or scaler: {e}")


# ==========================================
# 4. INPUT DATA SCHEMA
# ==========================================

class PredictionInput(BaseModel):

    CreditScore: int = Field(ge=0)
    Geography: str
    Gender: str
    Age: int = Field(ge=0)
    Tenure: int = Field(ge=0)
    Balance: float = Field(ge=0)
    NumOfProducts: int = Field(ge=1)
    HasCrCard: int = Field(ge=0, le=1)
    IsActiveMember: int = Field(ge=0, le=1)
    EstimatedSalary: float = Field(ge=0)


# ==========================================
# 5. PREDICTION ROUTE
# ==========================================

@app.post("/predict")
def make_prediction(data: PredictionInput):

    try:

        # Convert input into DataFrame
        features = pd.DataFrame([{
            "CreditScore": data.CreditScore,
            "Gender": data.Gender,
            "Age": data.Age,
            "Tenure": data.Tenure,
            "Balance": data.Balance,
            "NumOfProducts": data.NumOfProducts,
            "HasCrCard": data.HasCrCard,
            "IsActiveMember": data.IsActiveMember,
            "EstimatedSalary": data.EstimatedSalary
        }])

        # Encode Gender exactly like LabelEncoder
        gender_mapping = {
            "female": 0,
            "male": 1
        }

        gender_value = str(data.Gender).strip().lower()

        if gender_value not in gender_mapping:
            raise ValueError(
                "Gender must be Female or Male"
            )

        features["Gender"] = gender_mapping[gender_value]

        # Keep the same columns and order as training
        features = features[
            [
                "CreditScore",
                "Gender",
                "Age",
                "Tenure",
                "Balance",
                "NumOfProducts",
                "HasCrCard",
                "IsActiveMember",
                "EstimatedSalary"
            ]
        ]

        # Apply the scaler used during training
        features_scaled = scaler.transform(features)

        # Predict
        result = model.predict(features_scaled)

        prediction = int(
            np.asarray(result).reshape(-1)[0]
        )

        return {
    "prediction": "Churn" if prediction == 1 else "Not Churn",
    "result": (
        "The customer is likely to leave the bank."
        if prediction == 1
        else "The customer is likely to stay with the bank."
    )
}

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )
