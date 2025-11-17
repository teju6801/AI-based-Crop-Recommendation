from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib, json
import numpy as np
from .weather import get_weather
import pandas as pd
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="AI Crop Recommendation API", version="0.1.0")

# ✅ Enable CORS for mobile frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # You can later restrict to ["http://<your-ip>:19006"] or specific origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ Load model and encoder
clf = joblib.load("model/model.joblib")
le = joblib.load("model/label_encoder.joblib")
with open("model/feature_order.json") as f:
    FEATURES = json.load(f)

# ✅ Load economic data
ECON = pd.read_csv("data/crop_economics.csv")
ECON["crop"] = ECON["crop"].str.lower()
ECON = ECON.set_index("crop").to_dict(orient="index")

# ✅ Input data model
class Features(BaseModel):
    N: float = Field(..., description="Soil Nitrogen content")
    P: float = Field(..., description="Soil Phosphorus content")
    K: float = Field(..., description="Soil Potassium content")
    temperature: float = Field(..., description="Ambient temperature (°C)")
    humidity: float = Field(..., description="Relative humidity (%)")
    ph: float = Field(..., description="Soil pH")
    rainfall: float = Field(..., description="Annual/seasonal rainfall (mm)")

# ✅ Health check
@app.get("/health")
def health():
    return {"status": "ok"}

# ✅ Weather fetch
@app.get("/weather")
def weather(lat: float, lon: float):
    return get_weather(lat, lon)

# ✅ Root route
@app.get("/")
def root():
    return {"message": "🌱 AI Crop Recommendation API is running!"}

# ✅ Crop recommendation route
@app.post("/recommend")
def recommend(feats: Features, top_k: int = 3):
    # Build input feature vector in correct order
    x = np.array([[getattr(feats, k) for k in FEATURES]], dtype=float)
    probs = clf.predict_proba(x)[0]
    idxs = np.argsort(probs)[::-1][:top_k]
    labels = le.inverse_transform(idxs)

    out = []
    for i, lbl in zip(idxs, labels):
        crop = lbl.lower()
        score = float(probs[i])

        # Skip if no economic data
        if crop not in ECON or ECON[crop]["yield"] == 0 or ECON[crop]["price"] == 0:
            continue

        yield_val = float(ECON[crop]["yield"])
        price_val = float(ECON[crop]["price"])
        profit_val = yield_val * price_val

        out.append({
            "crop": crop,
            "score": round(score, 4),  # Rounded for cleaner mobile display
            "expected_yield": yield_val,
            "market_price": price_val,
            "expected_profit": round(profit_val, 2)
        })

    # ✅ Return compact result for React Native
    return {
        "status": "success",
        "recommendations": out
    }
