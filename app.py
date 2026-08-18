from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import os

app = FastAPI(
    title="Mobile Network Quality Prediction API",
    description="ML-Based Mobile Network Quality Prediction",
    version="1.0"
)

# Get the directory where app.py is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load trained ML files
MODEL_PATH = os.path.join(BASE_DIR, "logistic_regression_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "feature_columns.pkl")

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
feature_columns = joblib.load(FEATURES_PATH)


# Data received from Android application
class NetworkData(BaseModel):
    signal_strength: float
    download_speed: float
    upload_speed: float
    latency: float
    jitter: float


@app.get("/")
def home():
    return {
        "message": "Mobile Network Quality Prediction API is running"
    }


@app.post("/predict")
def predict(data: NetworkData):

    # Create input DataFrame
    input_data = pd.DataFrame([{
        "Signal Strength (dBm)": data.signal_strength,
        "Download Speed (Mbps)": data.download_speed,
        "Upload Speed (Mbps)": data.upload_speed,
        "Latency (ms)": data.latency,
        "Jitter (ms)": data.jitter
    }])

    # Make sure feature order is exactly the same as training
    input_data = input_data[feature_columns]

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Predict network quality
    prediction = model.predict(input_scaled)[0]

    # Get prediction probabilities
    probabilities = model.predict_proba(input_scaled)[0]

    classes = model.classes_

    probability_dict = {
        str(classes[i]): round(float(probabilities[i]) * 100, 2)
        for i in range(len(classes))
    }

    return {
        "network_quality": prediction,
        "probabilities": probability_dict
    }