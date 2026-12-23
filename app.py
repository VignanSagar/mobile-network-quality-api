from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import requests
import os

app = FastAPI(
    title="Mobile Network Quality Prediction API",
    description="ML-Based Mobile Network Quality Prediction with Live Location Tower Check",
    version="2.0"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "logistic_regression_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
feature_columns = joblib.load(os.path.join(BASE_DIR, "feature_columns.pkl"))

OPENCELLID_API_KEY = os.getenv("OPENCELLID_API_KEY", "")


class NetworkData(BaseModel):
    signal_strength: float
    download_speed: float
    upload_speed: float
    latency: float
    jitter: float


class LocationRequest(BaseModel):
    location_name: str


def run_prediction(signal, dl, ul, latency, jitter):
    input_data = pd.DataFrame([{
        "Signal Strength (dBm)": signal,
        "Download Speed (Mbps)": dl,
        "Upload Speed (Mbps)": ul,
        "Latency (ms)": latency,
        "Jitter (ms)": jitter
    }])[feature_columns]

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    probabilities = model.predict_proba(input_scaled)[0]
    prob_dict = {
        str(model.classes_[i]): round(float(probabilities[i]) * 100, 2)
        for i in range(len(model.classes_))
    }
    return str(prediction), prob_dict


def geocode_location(location_name: str):
    url = "https://geocoding-api.open-meteo.com/v1/search"
    params = {
        "name": location_name,
        "count": 1,
        "language": "en",
        "format": "json"
    }
    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()
    data = response.json()
    results = data.get("results", [])
    if not results:
        return None
    item = results[0]
    parts = [item.get("name", ""), item.get("admin1", ""), item.get("country", "")]
    display_name = ", ".join(p for p in parts if p)
    return float(item["latitude"]), float(item["longitude"]), display_name


def fetch_nearby_towers(lat: float, lon: float, delta: float = 0.005):
    url = "https://opencellid.org/cell/getInArea"
    lat_min = round(lat - delta, 5)
    lon_min = round(lon - delta, 5)
    lat_max = round(lat + delta, 5)
    lon_max = round(lon + delta, 5)
    params = {
        "key": OPENCELLID_API_KEY,
        "BBOX": f"{lat_min},{lon_min},{lat_max},{lon_max}",
