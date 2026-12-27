import json
from pathlib import Path
from search import search

BASE_DIR = Path(__file__).resolve().parent.parent
with open(BASE_DIR/"data"/"eval.json", encoding="utf-8") as f:
    questions = json.load(f)

for mode in ("semantic", "keyword", "hybrid"):
    hits, top1, misses = 0, 0, [] 
    for q in questions:
        results = search(q["question"], k=3, mode=mode)
        ranked = [(c["bank"], c["date"]) for c in results]
        target = (q["bank"], q["date"])
        found = target in ranked
        top1 += ranked[:1] == [target]
        hits += found
        if not found:
            misses.append(q["question"])
    print(f"\n{mode}: hit@3 = {hits}/{len(questions)} ({hits/len(questions):.0%}) | hit@1 = {top1}/{len(questions)} ({top1/len(questions):.0%})")
    for m in misses:
        print(" missed: ",m)