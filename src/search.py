import json
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent

with open(BASE_DIR / "data" / "chunks.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]
ids = [c["id"] for c in chunks]

model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
collection = chromadb.PersistentClient(
    path=str(BASE_DIR / "data" / "chroma")
).get_collection("central_banks")
bm25 = BM25Okapi([c["text"].lower().split() for c in chunks])


def build_filter(bank, after, before):
    conditions = []
    if bank:
        conditions.append({"bank": bank})
    if after:
        conditions.append({"date_int": {"$gte": int(after.replace("-", ""))}})
    if before:
        conditions.append({"date_int": {"$lte": int(before.replace("-", ""))}})
    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def search(question, k=4, bank=None, after=None, before=None):
    where = build_filter(bank, after, before)
    allowed = set(collection.get(where=where, include=[])["ids"])

    # semantic ranking (Chroma)
    q_vec = model.encode(question, prompt_name="query", normalize_embeddings=True)
    semantic = collection.query(
        query_embeddings=[q_vec.tolist()], n_results=20, where=where
    )["ids"][0]

    # keyword ranking (BM25), limited to the same filtered chunks
    scores = bm25.get_scores(question.lower().split())
    keyword = [ids[i] for i in scores.argsort()[::-1] if ids[i] in allowed][:20]

    # combine the two rankings (reciprocal rank fusion)
    fused = {}
    for ranking in (semantic, keyword):
        for position, chunk_id in enumerate(ranking):
            fused[chunk_id] = fused.get(chunk_id, 0) + 1 / (60 + position)

    by_id = {c["id"]: c for c in chunks}
    best = sorted(fused, key=fused.get, reverse=True)[:k]
    return [by_id[i] for i in best]