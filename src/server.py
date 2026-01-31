# src/server.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import os
import pandas as pd
import config

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")
RF_MODEL_PATH = os.path.join(MODEL_DIR, "fraud_rf_model.pkl")
RF_META_PATH = os.path.join(MODEL_DIR, "fraud_rf_model_metadata.pkl")

app = Flask(__name__)
CORS(app)

# Load Random Forest model
if not os.path.exists(RF_MODEL_PATH):
    raise RuntimeError("Random Forest model not found.")

rf_model = joblib.load(RF_MODEL_PATH)
rf_meta = joblib.load(RF_META_PATH)

FEATURES = list(config.FEATURES)
THRESHOLD = rf_meta.get("threshold", 0.05)

def build_features(payload):
    features = payload.get("features", {})
    row = {f: float(features.get(f, 0.0)) for f in FEATURES}
    return pd.DataFrame([row])

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        df = build_features(data)

        proba = rf_model.predict_proba(df[FEATURES])[:, 1][0]
        is_fraud = proba >= THRESHOLD

        return jsonify({
            "model": "random_forest_augmented",
            "probability": float(proba),
            "threshold": THRESHOLD,
            "is_fraud": bool(is_fraud)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
