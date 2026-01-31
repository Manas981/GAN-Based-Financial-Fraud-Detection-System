# train_and_save_model.py
import joblib
import pandas as pd
import os

from sklearn.ensemble import RandomForestClassifier
from db_utils import read_collection_as_df
import config

os.makedirs("model", exist_ok=True)

real_df = read_collection_as_df(
    config.RAW_COLLECTION,
    projection_fields=config.FEATURES + [config.LABEL_COL]
)

synthetic_df = read_collection_as_df(
    config.SYNTH_COLLECTION,
    projection_fields=config.FEATURES + [config.LABEL_COL]
)

# safe imputation
real_df[config.FEATURES] = real_df[config.FEATURES].fillna(real_df[config.FEATURES].median())
synthetic_df[config.FEATURES] = synthetic_df[config.FEATURES].fillna(real_df[config.FEATURES].median())

df = pd.concat([real_df, synthetic_df]).sample(frac=1)
X = df[config.FEATURES]
y = df[config.LABEL_COL]

model = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=config.RANDOM_STATE, class_weight=config.DEFAULT_CLASS_WEIGHT)
model.fit(X, y)

joblib.dump(model, "model/fraud_rf_model.pkl")
# save metadata
meta = {"threshold": config.DEFAULT_THRESHOLD, "class_weight": config.DEFAULT_CLASS_WEIGHT}
joblib.dump(meta, "model/fraud_rf_model_metadata.pkl")

print("✅ Model saved (model/fraud_rf_model.pkl) and metadata saved (model/fraud_rf_model_metadata.pkl)")
