import json
from pathlib import Path
import chromadb
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent

with open(BASE_DIR/"data"/"chunks.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]
vectors = np.load(BASE_DIR/"data"/"vectors.npy")

client = chromadb.PersistentClient(path=str(BASE_DIR/"data"/"chroma"))
collection = client.get_or_create_collection(
    "central_banks", metadata={"hnsw:space":"cosine"}
)

collection.upsert(
    ids=[c["id"] for c in chunks],
    embeddings=vectors.tolist(),
    documents=[c["text"] for c in chunks],
    metadatas=[
        {
            "bank": c["bank"],
            "date": c["date"],
            "date_int": int(c["date"].replace("-","")),
            "url": c["url"],
        }
        for c in chunks
    ],
)
print("Indexed:", collection.count())