import json
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent


DATA_FILE = BASE_DIR / "data" / "raw_data.json"

def chunk_text(text, max_words=200):
    chunks = []
    basket = []
    count = 0

    for paragraph in text.split("\n"):
        words = len(paragraph.split())

        if basket and count + words > max_words:
            chunks.append("\n".join(basket))
            basket = []
            count = 0
        basket.append(paragraph)
        count += words

    if basket:
        chunks.append("\n".join(basket))

    return chunks

with open(DATA_FILE, "r", encoding="utf-8") as file:
    documents = json.load(file)

with open(BASE_DIR/"data"/ "chunks.jsonl", "w", encoding="utf-8") as out:
    for doc in documents:
        for number, chunk in enumerate(chunk_text(doc["text"])):
            record = {
                "id": f"{doc['bank']} - {doc['date']} - {number}",
                "bank": doc['bank'],
                "date": doc['date'],
                "url": doc['url'],
                "text": chunk
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")