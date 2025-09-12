# #!/usr/bin/env python3

from google.cloud import storage
import json
import os
from dotenv import load_dotenv

load_dotenv()

bucket_name = os.getenv("GCS_BUCKET_NAME")
client = storage.Client.from_service_account_json(
    os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
)

def load_json_from_gcs(bucket_name, prefix="irm/"):
    """Load all JSON documents from a GCS bucket folder (prefix)."""
    bucket = client.bucket(bucket_name)
    blobs = bucket.list_blobs(prefix=prefix)
    docs = []
    for blob in blobs:
        if not blob.name.endswith(".json"):
            continue
        raw = blob.download_as_text()
        data = json.loads(raw)
        docs.append((blob.name, data))
    return docs

docs = load_json_from_gcs(bucket_name, prefix="irm/")
print(f"Loaded {len(docs)} JSON files")
