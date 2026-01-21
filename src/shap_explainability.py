import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

# =========================
# CONFIG
# =========================
REAL_DATA_PATH = "../Data/Raw/financial_fraud_detection_dataset.csv"
SYNTHETIC_DATA_PATH = "../Data/Synthetic/synthetic_fraud.csv"
OUTPUT_DIR = "../Data/Processed"

LABEL_COL = "is_fraud"
FEATURES = [
    "amount",
    "time_since_last_transaction",
    "spending_deviation_score",
    "velocity_score",
    "geo_anomaly_score"
]

RANDOM_STATE = 42
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# LOAD DATA
# =========================
real_df = pd.read_csv(REAL_DATA_PATH)
real_df = real_df[FEATURES + [LABEL_COL]]
real_df[FEATURES] = real_df[FEATURES].fillna(real_df[FEATURES].median())

synthetic_df = pd.read_csv(SYNTHETIC_DATA_PATH)

augmented_df = pd.concat([real_df, synthetic_df], ignore_index=True)
augmented_df = augmented_df.sample(frac=1, random_state=RANDOM_STATE)

X = augmented_df[FEATURES]
y = augmented_df[LABEL_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    stratify=y,
    random_state=RANDOM_STATE
)

# =========================
# TRAIN MODEL
# =========================
model = RandomForestClassifier(
    n_estimators=200,
    n_jobs=-1,
    random_state=RANDOM_STATE
)

model.fit(X_train, y_train)

# =========================
# GLOBAL EXPLANATION (Permutation Importance)
# =========================
print("Computing global feature importance...")

result = permutation_importance(
    model,
    X_test,
    y_test,
    n_repeats=5,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

importances = pd.Series(result.importances_mean, index=FEATURES)

plt.figure(figsize=(7,4))
sns.barplot(x=importances.values, y=importances.index)
plt.title("Global Feature Importance (Explainability)")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/global_feature_importance.png")
plt.close()

# =========================
# LOCAL EXPLANATION (ONE FRAUD CASE)
# =========================
fraud_sample = X_test[y_test == True].iloc[0]

prediction = model.predict([fraud_sample])[0]
proba = model.predict_proba([fraud_sample])[0][1]

local_explanation = pd.DataFrame({
    "Feature": FEATURES,
    "Value": fraud_sample.values
})

local_explanation.to_csv(
    f"{OUTPUT_DIR}/local_fraud_case_explanation.csv",
    index=False
)

print("✅ Explainability completed safely.")
print(f"Fraud probability for sample: {proba:.4f}")
