import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent

with open(BASE_DIR / "data" / "chunks.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]
    texts = [f"{c['bank']} statement, {c['date']}\n{c['text']}" for c in chunks]

model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
np.save(BASE_DIR / "data" / "vectors.npy", vectors)
print("Saved", vectors.shape)