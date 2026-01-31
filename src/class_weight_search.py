# class_weight_search.py
import os
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import recall_score, precision_score, f1_score, average_precision_score

from db_utils import read_collection_as_df
import config

OUT = "Data/Processed"
os.makedirs(OUT, exist_ok=True)

def load_real():
    df = read_collection_as_df(config.RAW_COLLECTION, projection_fields=config.FEATURES + [config.LABEL_COL])
    df[config.FEATURES] = df[config.FEATURES].fillna(df[config.FEATURES].median())
    return df

def main():
    df = load_real()
    train_real, test_real = train_test_split(df, test_size=0.25, stratify=df[config.LABEL_COL], random_state=config.RANDOM_STATE)
    train_sub, val_sub = train_test_split(train_real, test_size=0.2, stratify=train_real[config.LABEL_COL], random_state=config.RANDOM_STATE)

    X_tr = train_sub[config.FEATURES]; y_tr = train_sub[config.LABEL_COL]
    X_val = val_sub[config.FEATURES]; y_val = val_sub[config.LABEL_COL]

    multipliers = [1, 5, 10, 20, 50, 100]
    rows = []
    for m in multipliers:
        cw = {0:1, 1:m}
        model = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=config.RANDOM_STATE, class_weight=cw)
        print("Training with positive multiplier:", m)
        model.fit(X_tr, y_tr)
        val_proba = model.predict_proba(X_val)[:,1]
        for thr in [0.02, 0.05, 0.1]:
            pred = (val_proba >= thr).astype(int)
            prec = precision_score(y_val, pred, zero_division=0)
            rec = recall_score(y_val, pred, zero_division=0)
            f1 = f1_score(y_val, pred, zero_division=0)
            pr_auc = average_precision_score(y_val, val_proba)
            rows.append((m, thr, prec, rec, f1, pr_auc))
    res = pd.DataFrame(rows, columns=["pos_multiplier","threshold","precision","recall","f1","pr_auc"])
    res.to_csv(os.path.join(OUT,"class_weight_search_results.csv"), index=False)
    print("Saved class weight search results to Data/Processed/class_weight_search_results.csv")

if __name__ == "__main__":
    main()
