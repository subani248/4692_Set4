
# SET 4 - TASK E: FASTAPI MODEL DEPLOYMENT

import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

# Initialize FastAPI
app = FastAPI(title="Air Quality Classification API")

# Load trained model
model = joblib.load("models/best_model.pkl")

# Input data format
class AirQualityInput(BaseModel):
    temperature_c: float
    humidity_pct: float
    pm25: float
    pm10: float
    no2: float
    wind_speed: float

# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Air Quality Classification API is running"
    }

# Prediction endpoint
@app.post("/predict")
def predict(data: AirQualityInput):

    input_data = pd.DataFrame([data.model_dump()])

    prediction = model.predict(input_data)

    return {
        "predicted_air_quality": str(prediction[0])
    }

