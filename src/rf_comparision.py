import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score
)

from db_utils import read_collection_as_df
import config

OUT_DIR = os.path.join("Data", "Processed")
os.makedirs(OUT_DIR, exist_ok=True)

RND = config.RANDOM_STATE
THRESHOLD = config.DEFAULT_THRESHOLD
CLASS_WEIGHT = config.DEFAULT_CLASS_WEIGHT

def train_rf(X, y):
    model = RandomForestClassifier(
        n_estimators=200,
        n_jobs=-1,
        random_state=RND,
        class_weight=CLASS_WEIGHT
    )
    model.fit(X, y)
    return model

def evaluate(model, X_test, y_test, tag):
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= THRESHOLD).astype(int)

    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)

    print(f"\n===== {tag} =====")
    print(classification_report(y_test, y_pred, zero_division=0))
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")
    print(f"PR-AUC   : {pr_auc:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(tag)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/confusion_matrix_{tag.replace(' ', '_')}.png")
    plt.close()

    return recall, f1

print("Loading REAL data from MongoDB...")
real_df = read_collection_as_df(
    config.RAW_COLLECTION,
    projection_fields=config.FEATURES + [config.LABEL_COL]
)

real_df[config.FEATURES] = real_df[config.FEATURES].fillna(
    real_df[config.FEATURES].median()
)

# Real-only split
train_real, test_real = train_test_split(
    real_df,
    test_size=0.25,
    stratify=real_df[config.LABEL_COL],
    random_state=RND
)

X_test = test_real[config.FEATURES]
y_test = test_real[config.LABEL_COL]

print("\nTraining BASELINE (real data only)...")
baseline_model = train_rf(
    train_real[config.FEATURES],
    train_real[config.LABEL_COL]
)

baseline_recall, baseline_f1 = evaluate(
    baseline_model,
    X_test,
    y_test,
    "Baseline (Real Only)"
)

print("\nLoading SYNTHETIC data...")
synthetic_df = read_collection_as_df(
    config.SYNTH_COLLECTION,
    projection_fields=config.FEATURES + [config.LABEL_COL]
)

synthetic_df[config.FEATURES] = synthetic_df[config.FEATURES].fillna(
    real_df[config.FEATURES].median()
)

augmented_train = pd.concat(
    [train_real, synthetic_df],
    ignore_index=True
).sample(frac=1, random_state=RND)

print("Training AUGMENTED model (real + synthetic)...")
aug_model = train_rf(
    augmented_train[config.FEATURES],
    augmented_train[config.LABEL_COL]
)

aug_recall, aug_f1 = evaluate(
    aug_model,
    X_test,
    y_test,
    "Augmented (Real + Synthetic)"
)

print("\n===== FINAL COMPARISON =====")
print(f"Baseline Recall : {baseline_recall:.4f}")
print(f"Augmented Recall: {aug_recall:.4f}")
print(f"Recall Gain     : {aug_recall - baseline_recall:.4f}")

print(f"\nBaseline F1 : {baseline_f1:.4f}")
print(f"Augmented F1: {aug_f1:.4f}")
print(f"F1 Gain     : {aug_f1 - baseline_f1:.4f}")
