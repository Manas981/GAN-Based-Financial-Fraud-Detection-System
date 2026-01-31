import pandas as pd
from pathlib import Path
from pymongo import MongoClient
from src.config import MONGO_URI, DB_NAME, RAW_COLLECTION

CSV_PATH = Path("Data/Raw/financial_fraud_detection_dataset.csv")

def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"CSV file not found at {CSV_PATH}\n"
            "Place the dataset in Data/Raw/ before running this script."
        )

    print("📄 Loading CSV...")
    df = pd.read_csv(CSV_PATH)

    print(f"✔ CSV loaded: {len(df):,} rows")

    client = MongoClient(MONGO_URI)
    db = client[DB_NAME]
    collection = db[RAW_COLLECTION]

    print("🗑 Clearing existing collection (if any)...")
    collection.delete_many({})

    print("📦 Inserting documents into MongoDB...")
    collection.insert_many(df.to_dict(orient="records"))

    print("✅ Import completed successfully!")
    print(f"📊 Documents in MongoDB: {collection.count_documents({}):,}")

if __name__ == "__main__":
    main()
