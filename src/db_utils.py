# db_utils.py
from pymongo import MongoClient
import pandas as pd
import config
import time, hashlib

_client = None

def get_client():
    global _client
    if _client is None:
        _client = MongoClient(config.MONGO_URI)
    return _client

def get_db():
    return get_client()[config.DB_NAME]

def read_collection_as_df(collection_name, projection_fields=None, query=None):
    db = get_db()
    coll = db[collection_name]

    projection = {f: 1 for f in projection_fields} if projection_fields else {}
    projection["_id"] = 0

    cursor = coll.find(query or {}, projection, no_cursor_timeout=True)
    docs = list(cursor)
    cursor.close()

    return pd.DataFrame(docs)

def insert_dataframe(collection_name, df, is_synthetic: bool = True, batch_size: int = 2000):
    """
    Insert DataFrame into collection. Adds:
      - is_synthetic: True/False
      - generated_at: unix timestamp
      - generator_id : short stable hash (non-sensitive)
    """
    if df is None or df.empty:
        return

    now = int(time.time())
    generator_id = hashlib.sha1(("synthetic_v1").encode("utf-8")).hexdigest()[:8]

    records = []
    for _, row in df.iterrows():
        doc = row.to_dict()
        # ensure we don't accidentally keep a real _id if present
        doc.pop("_id", None)
        doc["is_synthetic"] = bool(is_synthetic)
        doc["generated_at"] = now
        doc["generator_id"] = generator_id
        records.append(doc)

    db = get_db()
    # insert in batches to avoid huge single insert
    for i in range(0, len(records), batch_size):
        db[collection_name].insert_many(records[i:i+batch_size])
