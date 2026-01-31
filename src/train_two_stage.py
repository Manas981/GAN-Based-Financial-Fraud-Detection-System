import os
import hashlib
import joblib
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, precision_score, recall_score, f1_score, average_precision_score, roc_auc_score
import lightgbm as lgb
import xgboost as xgb

from db_utils import read_collection_as_df
import config

MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

# ---------------------------
# Helpers
# ---------------------------
def safe_hash(x):
    # return short stable hash; accepts strings or numbers
    return hashlib.sha1(str(x).encode("utf-8")).hexdigest()[:8]

def add_temporal_features(df):
    """If TIMESTAMP_COL present, add hour, weekday, day_of_month features safely."""
    ts_col = getattr(config, "TIMESTAMP_COL", None)
    if ts_col and ts_col in df.columns:
        df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
        df["hour"] = df[ts_col].dt.hour.fillna(-1).astype(int)
        df["weekday"] = df[ts_col].dt.weekday.fillna(-1).astype(int)
        df["day_of_month"] = df[ts_col].dt.day.fillna(-1).astype(int)
    else:
        # fallback placeholders to keep column shape stable
        df["hour"] = -1
        df["weekday"] = -1
        df["day_of_month"] = -1
    return df

def add_behavioral_features(df, uid_col=None):
    """If uid_col present, compute per-user aggregates (mean amount, count, median time_since_last_transaction).
       For large datasets this uses groupby+merge which requires RAM.
    """
    if uid_col and uid_col in df.columns:
        # hash the id for privacy, create uid_hash
        df["uid_hash"] = df[uid_col].apply(lambda x: safe_hash(x))
        # aggregate by uid_hash
        aggs = df.groupby("uid_hash").agg({
            "amount": ["mean", "median"],
            "time_since_last_transaction": "median",
        })
        aggs.columns = ["uid_amount_mean", "uid_amount_median", "uid_timegap_median"]
        aggs = aggs.reset_index()

        df = df.merge(aggs, on="uid_hash", how="left")

        # counts in last 7/30 days - requires timestamp presence
        ts_col = getattr(config, "TIMESTAMP_COL", None)
        if ts_col and ts_col in df.columns:
            # compute counts per uid in last 30 days relative to each txn requires advanced windowing.
            # We'll add simple total_count per uid as a cheap proxy
            counts = df.groupby("uid_hash").size().reset_index(name="uid_txn_count")
            df = df.merge(counts, on="uid_hash", how="left")
        else:
            df["uid_txn_count"] = df["uid_hash"].map(df["uid_hash"].value_counts())
    else:
        # fill with global medians if no uid
        df["uid_amount_mean"] = df["amount"].median()
        df["uid_amount_median"] = df["amount"].median()
        df["uid_timegap_median"] = df.get("time_since_last_transaction", pd.Series([np.nan]*len(df))).median()
        df["uid_txn_count"] = 0
    return df

def prepare_features(df):
    # base features from config
    feat_list = list(config.FEATURES)  # make a copy
    # add temporal/behavioral columns if we created them
    df = add_temporal_features(df)
    df = add_behavioral_features(df, uid_col=getattr(config, "USER_ID_COL", None))
    # include the new features
    extra_feats = ["hour", "weekday", "day_of_month", "uid_amount_mean", "uid_amount_median", "uid_timegap_median", "uid_txn_count"]
    for c in extra_feats:
        if c not in df.columns:
            df[c] = 0
    all_feats = feat_list + extra_feats
    # ensure no NaNs
    df[all_feats] = df[all_feats].fillna(df[all_feats].median())
    return df, all_feats

# ---------------------------
# Main
# ---------------------------
def main():
    print("Loading REAL dataset (full) from MongoDB...")
    real_df = read_collection_as_df(config.RAW_COLLECTION, projection_fields=(config.FEATURES + [config.LABEL_COL] + ([config.TIMESTAMP_COL] if getattr(config, "TIMESTAMP_COL", None) else []) + ([config.USER_ID_COL] if getattr(config, "USER_ID_COL", None) else [])))
    if real_df.empty:
        raise RuntimeError("No real data found in raw_transactions.")

    # mark synthetic flag not present in real; ensure it's false if existing
    real_df["is_synthetic"] = False

    # hold out test_real (untouched)
    train_real, test_real = train_test_split(real_df, test_size=0.25, stratify=real_df[config.LABEL_COL], random_state=config.RANDOM_STATE)
    print(f"Real: total={len(real_df)} train_real={len(train_real)} test_real={len(test_real)}")

    print("Loading SYNTHETIC data (if any)...")
    synth_df = read_collection_as_df(config.SYNTH_COLLECTION, projection_fields=(config.FEATURES + [config.LABEL_COL] + ([config.TIMESTAMP_COL] if getattr(config, "TIMESTAMP_COL", None) else []) + ([config.USER_ID_COL] if getattr(config, "USER_ID_COL", None) else [])))
    if synth_df is None:
        synth_df = pd.DataFrame(columns=(config.FEATURES + [config.LABEL_COL]))
    synth_df["is_synthetic"] = True

    # ---------- Prepare features ----------
    print("Preparing features for train_real...")
    train_real_proc, feat_cols = prepare_features(train_real.copy())
    print("Preparing features for synthetic (will align columns)...")
    synth_proc, _ = prepare_features(synth_df.copy())
    print("Preparing features for test_real...")
    test_proc, _ = prepare_features(test_real.copy())

    # Align columns & combine for stage1 training
    X_train_stage1 = pd.concat([train_real_proc[feat_cols], synth_proc[feat_cols]], ignore_index=True).reset_index(drop=True)
    y_train_stage1 = pd.concat([train_real_proc[config.LABEL_COL], synth_proc[config.LABEL_COL]], ignore_index=True).reset_index(drop=True)

    X_test = test_proc[feat_cols]
    y_test = test_proc[config.LABEL_COL]

    # ---------------- Stage 1: LightGBM (high recall) ----------------
    print("Training Stage-1 LightGBM (high recall)...")
    # use scale_pos_weight or class_weight
    pos = int(y_train_stage1.sum())
    neg = len(y_train_stage1) - pos
    scale_pos_weight = max(1.0, neg / max(1, pos))

    lgb_params = {
        "objective": "binary",
        "n_estimators": 500,
        "learning_rate": 0.05,
        "num_leaves": 64,
        "n_jobs": -1,
        "random_state": config.RANDOM_STATE
    }
    # Use class weight via is_unbalance or scale_pos_weight
    model_stage1 = lgb.LGBMClassifier(**lgb_params)
    # Fit (you can add early_stopping using lgb.Dataset for large data)
    model_stage1.fit(X_train_stage1, y_train_stage1)

    # Evaluate stage1 on test (probabilities)
    stage1_proba_test = model_stage1.predict_proba(X_test)[:, 1]
    print("Stage-1 performance (raw probabilities):")
    print("ROC-AUC:", roc_auc_score(y_test, stage1_proba_test))
    print("PR-AUC:", average_precision_score(y_test, stage1_proba_test))

    # Save stage1 model
    joblib.dump(model_stage1, os.path.join(MODEL_DIR, "stage1_lgb_model.pkl"))
    print("Saved stage1 model -> model/stage1_lgb_model.pkl")

    # ---------------- Candidate selection ----------------
    stage1_thr = getattr(config, "STAGE1_THRESHOLD", 0.02)
    print(f"Selecting Stage-1 candidates with threshold={stage1_thr}")
    # apply on train_real_proc to build stage2 training set (use the same stage1 model)
    train_all_for_stage1 = pd.concat([train_real_proc, synth_proc], ignore_index=True)  # keep index aligned
    X_all_stage1 = train_all_for_stage1[feat_cols]
    stage1_proba_all = model_stage1.predict_proba(X_all_stage1)[:, 1]
    train_all_for_stage1 = train_all_for_stage1.reset_index(drop=True)
    train_all_for_stage1["stage1_proba"] = stage1_proba_all

    # Candidates are those >= stage1_thr
    candidates = train_all_for_stage1[train_all_for_stage1["stage1_proba"] >= stage1_thr].copy()
    print(f"Stage-1 candidates count: {len(candidates)}")

    # If too few positives for training stage2, relax threshold (rare)
    if len(candidates) < 1000:
        print("Very few candidates; lowering threshold to 0.01 for stage2 training.")
        stage1_thr = 0.01
        candidates = train_all_for_stage1[train_all_for_stage1["stage1_proba"] >= stage1_thr].copy()
        print("New candidates:", len(candidates))

    # ---------------- Stage 2: XGBoost (precision refiner) ----------------
    # Train on candidates: label=original is_fraud
    if candidates.empty:
        print("No candidates for stage2. Skipping stage2 training.")
        # Save metadata only
        metadata = {"stage1_threshold": getattr(config, "STAGE1_THRESHOLD", 0.02)}
        joblib.dump(metadata, os.path.join(MODEL_DIR, "pipeline_metadata.pkl"))
        print("Saved metadata. Exiting.")
        return

    # To avoid severe class imbalance in candidates, we can downsample negatives or upsample positives
    pos_cand = candidates[candidates[config.LABEL_COL] == True]
    neg_cand = candidates[candidates[config.LABEL_COL] == False]

    # Keep all positives, sample negatives up to 5x positives (or at most 100k)
    if len(pos_cand) > 0:
        neg_sample_size = min(len(neg_cand), max(100000, len(pos_cand) * 5))
        neg_sample = neg_cand.sample(n=neg_sample_size, random_state=config.RANDOM_STATE) if len(neg_cand) > 0 else neg_cand
        stage2_train = pd.concat([pos_cand, neg_sample], ignore_index=True).sample(frac=1, random_state=config.RANDOM_STATE)
    else:
        # No positive candidates found (unlikely). Use a balanced random sample of overall train to build stage2
        stage2_train = train_all_for_stage1.sample(n=min(50000, len(train_all_for_stage1)), random_state=config.RANDOM_STATE)

    X_stage2 = stage2_train[feat_cols + ["stage1_proba"]]
    y_stage2 = stage2_train[config.LABEL_COL]

    print("Training Stage-2 XGBoost (precision refiner)...")
    xgb_params = {
        "objective": "binary:logistic",
        "n_estimators": 300,
        "learning_rate": 0.05,
        "use_label_encoder": False,
        "eval_metric": "auc",
        "random_state": config.RANDOM_STATE,
        "n_jobs": -1
    }
    model_stage2 = xgb.XGBClassifier(**xgb_params)
    model_stage2.fit(X_stage2, y_stage2)

    joblib.dump(model_stage2, os.path.join(MODEL_DIR, "stage2_xgb_model.pkl"))
    print("Saved stage2 model -> model/stage2_xgb_model.pkl")

    # ---------------- Evaluate full pipeline on test set ----------------
    # Stage1 -> candidates -> stage2 -> final
    test_stage1_proba = stage1_proba_test
    test_stage1_preds = (test_stage1_proba >= stage1_thr).astype(int)
    test_candidates_idx = np.where(test_stage1_proba >= stage1_thr)[0]
    print("Stage1 flagged candidates on test:", len(test_candidates_idx))

    # Prepare stage2 features for those candidates
    if len(test_candidates_idx) > 0:
        X_test_candidates = X_test.iloc[test_candidates_idx].copy()
        X_test_candidates["stage1_proba"] = test_stage1_proba[test_candidates_idx]
        # stage2 predict_proba
        stage2_proba = model_stage2.predict_proba(X_test_candidates)[:,1]
        # final threshold for stage2 (we can use 0.5 or tune later)
        final_preds = np.zeros(len(X_test), dtype=int)
        # those not flagged by stage1 remain 0
        final_preds[test_candidates_idx] = (stage2_proba >= 0.5).astype(int)
    else:
        final_preds = np.zeros(len(X_test), dtype=int)

    # Metrics
    print("\n===== PIPELINE EVALUATION (test real) =====")
    print("Classification report for final pipeline:")
    print(classification_report(y_test, final_preds, zero_division=0))
    print("Precision:", precision_score(y_test, final_preds, zero_division=0))
    print("Recall:", recall_score(y_test, final_preds, zero_division=0))
    print("F1:", f1_score(y_test, final_preds, zero_division=0))
    print("ROC-AUC stage1:", roc_auc_score(y_test, test_stage1_proba))
    print("PR-AUC stage1:", average_precision_score(y_test, test_stage1_proba))

    # Save pipeline metadata (thresholds)
    metadata = {
        "stage1_threshold": stage1_thr,
        "stage2_threshold": 0.5,
        "feature_list": feat_cols
    }
    joblib.dump(metadata, os.path.join(MODEL_DIR, "pipeline_metadata.pkl"))
    print("Saved pipeline metadata -> model/pipeline_metadata.pkl")

if __name__ == "__main__":
    main()
