import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# =========================
# CONFIG
# =========================
REAL_DATA_PATH = "../Data/Raw/financial_fraud_detection_dataset.csv"
SYNTHETIC_DATA_PATH = "../Data/Synthetic/synthetic_fraud.csv"
MODEL_PATH = "../model/fraud_rf_model.pkl"

LABEL_COL = "is_fraud"
FEATURES = [
    "amount",
    "time_since_last_transaction",
    "spending_deviation_score",
    "velocity_score",
    "geo_anomaly_score"
]

os.makedirs("../model", exist_ok=True)

# =========================
# LOAD DATA
# =========================
real_df = pd.read_csv(REAL_DATA_PATH)
real_df = real_df[FEATURES + [LABEL_COL]]
real_df[FEATURES] = real_df[FEATURES].fillna(real_df[FEATURES].median())

synthetic_df = pd.read_csv(SYNTHETIC_DATA_PATH)

# Augmented dataset
df = pd.concat([real_df, synthetic_df], ignore_index=True)
df = df.sample(frac=1, random_state=42)

X = df[FEATURES]
y = df[LABEL_COL]

# =========================
# TRAIN MODEL
# =========================
model = RandomForestClassifier(
    n_estimators=200,
    n_jobs=-1,
    random_state=42
)

model.fit(X, y)

# =========================
# SAVE MODEL
# =========================
joblib.dump(model, MODEL_PATH)

print(f"✅ Model saved at {MODEL_PATH}")
