import streamlit as st
import pandas as pd
import joblib

# =========================
# CONFIG
# =========================
MODEL_PATH = "model/fraud_rf_model.pkl"

FEATURES = [
    "amount",
    "time_since_last_transaction",
    "spending_deviation_score",
    "velocity_score",
    "geo_anomaly_score"
]

# =========================
# LOAD MODEL
# =========================
model = joblib.load(MODEL_PATH)

st.set_page_config(page_title="Fraud Detection System", layout="centered")

st.title("💳 Fraud Detection System (GAN-Augmented)")
st.write("Predict whether a transaction is **Fraudulent or Legitimate**")

# =========================
# OPTION 1: MANUAL INPUT
# =========================
st.header("🔹 Predict Single Transaction")

amount = st.number_input("Transaction Amount", min_value=0.0)
time_gap = st.number_input("Time Since Last Transaction")
spending_dev = st.number_input("Spending Deviation Score")
velocity = st.number_input("Velocity Score")
geo_anomaly = st.number_input("Geo-Anomaly Score")

if st.button("Predict Transaction"):
    input_df = pd.DataFrame([[
        amount, time_gap, spending_dev, velocity, geo_anomaly
    ]], columns=FEATURES)

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    if prediction:
        st.error(f"🚨 FRAUD DETECTED (Probability: {probability:.2f})")
    else:
        st.success(f"✅ Legitimate Transaction (Probability: {probability:.2f})")

# =========================
# OPTION 2: CSV UPLOAD
# =========================
st.header("📂 Upload CSV for Batch Prediction")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    if all(col in df.columns for col in FEATURES):
        preds = model.predict(df[FEATURES])
        probs = model.predict_proba(df[FEATURES])[:, 1]

        df["Fraud_Prediction"] = preds
        df["Fraud_Probability"] = probs

        st.write(df.head())
        st.download_button(
            "Download Results",
            df.to_csv(index=False),
            "fraud_predictions.csv",
            "text/csv"
        )
    else:
        st.error("CSV does not contain required feature columns.")
