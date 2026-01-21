import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    recall_score
)

# =========================
# CONFIG
# =========================
REAL_DATA_PATH = "../Data/Raw/financial_fraud_detection_dataset.csv"
SYNTHETIC_DATA_PATH = "../Data/Synthetic/synthetic_fraud.csv"
OUTPUT_DIR = "../Data/Processed/"

LABEL_COL = "is_fraud"
FEATURES = [
    "amount",
    "time_since_last_transaction",
    "spending_deviation_score",
    "velocity_score",
    "geo_anomaly_score"
]

RANDOM_STATE = 42

import os
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# HELPER FUNCTION
# =========================
def train_and_evaluate(df, tag):
    X = df[FEATURES]
    y = df[LABEL_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.25,
        stratify=y,
        random_state=RANDOM_STATE
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        n_jobs=-1,
        random_state=RANDOM_STATE
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    recall = recall_score(y_test, y_pred)

    print(f"\n===== {tag} RESULTS =====")
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix ({tag})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/confusion_matrix_{tag.lower().replace(' ', '_')}.png")
    plt.close()

    return recall, model

# =========================
# LOAD REAL DATA
# =========================
print("Loading real (sampled) dataset...")
real_df = pd.read_csv(REAL_DATA_PATH)

real_df = real_df[FEATURES + [LABEL_COL]]
real_df[FEATURES] = real_df[FEATURES].fillna(real_df[FEATURES].median())

# =========================
# BASELINE (BEFORE GAN)
# =========================
baseline_recall, baseline_model = train_and_evaluate(
    real_df,
    tag="Before GAN"
)

# =========================
# LOAD SYNTHETIC DATA
# =========================
print("\nLoading synthetic fraud data...")
synthetic_df = pd.read_csv(SYNTHETIC_DATA_PATH)

# =========================
# AUGMENT DATASET
# =========================
augmented_df = pd.concat([real_df, synthetic_df], ignore_index=True)

# Shuffle
augmented_df = augmented_df.sample(frac=1, random_state=RANDOM_STATE)

# =========================
# AFTER GAN
# =========================
gan_recall, gan_model = train_and_evaluate(
    augmented_df,
    tag="After GAN"
)

# =========================
# FINAL COMPARISON
# =========================
print("\n===== FINAL RECALL COMPARISON =====")
print(f"Fraud Recall Before GAN : {baseline_recall:.4f}")
print(f"Fraud Recall After GAN  : {gan_recall:.4f}")

improvement = gan_recall - baseline_recall
print(f"Recall Improvement      : {improvement:.4f}")
