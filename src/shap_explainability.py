import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from db_utils import read_collection_as_df
import config
import os

os.makedirs("Data/Processed", exist_ok=True)

real_df = read_collection_as_df(
    config.RAW_COLLECTION,
    projection_fields=config.FEATURES + [config.LABEL_COL]
)

synthetic_df = read_collection_as_df(
    config.SYNTH_COLLECTION,
    projection_fields=config.FEATURES + [config.LABEL_COL]
)

df = pd.concat([real_df, synthetic_df]).sample(frac=1)
X = df[config.FEATURES]
y = df[config.LABEL_COL]

X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y)

model = RandomForestClassifier(n_estimators=200, n_jobs=-1)
model.fit(X_tr, y_tr)

print("Computing explainability...")
result = permutation_importance(model, X_te, y_te, n_repeats=5, n_jobs=-1)
imp = pd.Series(result.importances_mean, index=config.FEATURES)

sns.barplot(x=imp.values, y=imp.index)
plt.savefig("Data/Processed/global_feature_importance.png")
plt.close()

print("✅ Explainability complete")
