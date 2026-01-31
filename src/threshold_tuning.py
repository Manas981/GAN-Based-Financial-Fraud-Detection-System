# threshold_tuning.py
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score

from db_utils import read_collection_as_df
import config

OUT = "Data/Processed"
os.makedirs(OUT, exist_ok=True)

MODEL_PATH = None  # set to existing model path if you want to evaluate it

def train_default_model(X, y, class_weight=None):
    model = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=config.RANDOM_STATE, class_weight=class_weight)
    model.fit(X, y)
    return model

def load_data():
    real = read_collection_as_df(config.RAW_COLLECTION, projection_fields=config.FEATURES + [config.LABEL_COL])
    real[config.FEATURES] = real[config.FEATURES].fillna(real[config.FEATURES].median())
    return real

def main():
    df = load_data()
    train_real, test_real = train_test_split(df, test_size=0.25, stratify=df[config.LABEL_COL], random_state=config.RANDOM_STATE)
    train_sub, val_sub = train_test_split(train_real, test_size=0.2, stratify=train_real[config.LABEL_COL], random_state=config.RANDOM_STATE)

    X_train = train_sub[config.FEATURES]; y_train = train_sub[config.LABEL_COL]
    X_val = val_sub[config.FEATURES]; y_val = val_sub[config.LABEL_COL]
    X_test = test_real[config.FEATURES]; y_test = test_real[config.LABEL_COL]

    if MODEL_PATH and os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
    else:
        model = train_default_model(X_train, y_train, class_weight=config.DEFAULT_CLASS_WEIGHT)
        joblib.dump(model, "model/threshold_tuning_model.pkl")

    val_proba = model.predict_proba(X_val)[:,1]
    test_proba = model.predict_proba(X_test)[:,1]

    thresholds = np.concatenate((np.linspace(0.001,0.01,10), np.linspace(0.01,0.05,9), np.linspace(0.05,0.5,10)))
    rows = []
    for t in thresholds:
        pred = (val_proba >= t).astype(int)
        prec = precision_score(y_val, pred, zero_division=0)
        rec = recall_score(y_val, pred, zero_division=0)
        f1 = f1_score(y_val, pred, zero_division=0)
        rows.append((t, prec, rec, f1))
    res = pd.DataFrame(rows, columns=["threshold","precision","recall","f1"])
    res.to_csv(os.path.join(OUT,"threshold_tuning_validation.csv"), index=False)

    plt.figure(figsize=(8,5))
    plt.plot(res["threshold"], res["precision"], label="precision")
    plt.plot(res["threshold"], res["recall"], label="recall")
    plt.plot(res["threshold"], res["f1"], label="f1")
    plt.xscale("log")
    plt.xlabel("threshold (log scale)")
    plt.ylabel("score")
    plt.title("Threshold tuning (on validation set)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT,"threshold_vs_metrics.png"))
    plt.close()

    best = res.iloc[res["f1"].idxmax()]
    print("Best threshold on validation by F1:", best.to_dict())

    chosen_t = float(best["threshold"])
    test_pred = (test_proba >= chosen_t).astype(int)
    from sklearn.metrics import precision_score, recall_score, f1_score
    print(f"\nOn test (threshold={chosen_t:.5f}): precision={precision_score(y_test,test_pred):.4f}, recall={recall_score(y_test,test_pred):.4f}, f1={f1_score(y_test,test_pred):.4f}")

if __name__ == "__main__":
    main()
