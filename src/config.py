import os

# MongoDB connection (use env var in production)
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = "Fraud_Detection"

RAW_COLLECTION = "raw_transactions"
SYNTH_COLLECTION = "synthetic_transactions"

LABEL_COL = "is_fraud"

FEATURES = [
    "amount",
    "time_since_last_transaction",
    "spending_deviation_score",
    "velocity_score",
    "geo_anomaly_score"
]

# Optional columns - set to None if not present
TIMESTAMP_COL = None   # e.g. "transaction_time" or None
USER_ID_COL = None     # e.g. "account_id" or None

# Defaults for training / evaluation
RANDOM_STATE = 42
DEFAULT_CLASS_WEIGHT = {0: 1, 1: 20}
DEFAULT_THRESHOLD = 0.05

# Two-stage defaults
STAGE1_THRESHOLD = 0.02
STAGE1_CLASS_WEIGHT = {0: 1, 1: 20}
STAGE2_CLASS_WEIGHT = None
