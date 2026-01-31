import os
import argparse
import joblib
import pandas as pd
import numpy as np
from train_two_stage import prepare_features  # reuse feature code (or copy helper)

MODEL_DIR = "model"

def load_models():
    stage1 = joblib.load(os.path.join(MODEL_DIR, "stage1_lgb_model.pkl"))
    stage2 = joblib.load(os.path.join(MODEL_DIR, "stage2_xgb_model.pkl"))
    meta = joblib.load(os.path.join(MODEL_DIR, "pipeline_metadata.pkl"))
    return stage1, stage2, meta

def predict_batch(df, stage1, stage2, meta):
    df_proc, feat_cols = prepare_features(df.copy())
    X = df_proc[feat_cols]
    stage1_proba = stage1.predict_proba(X)[:, 1]
    candidates_mask = stage1_proba >= meta["stage1_threshold"]
    final_preds = np.zeros(len(df), dtype=int)
    if candidates_mask.sum() > 0:
        X_cand = X[candidates_mask].copy()
        X_cand["stage1_proba"] = stage1_proba[candidates_mask]
        stage2_proba = stage2.predict_proba(X_cand)[:,1]
        final_preds[candidates_mask] = (stage2_proba >= meta["stage2_threshold"]).astype(int)
    df["is_fraud_pred"] = final_preds
    df["stage1_proba"] = stage1_proba
    return df

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", help="CSV file with transactions to predict", required=True)
    args = parser.parse_args()
    df = pd.read_csv(args.file)
    stage1, stage2, meta = load_models()
    out = predict_batch(df, stage1, stage2, meta)
    print(out[["is_fraud_pred","stage1_proba"]].head())
