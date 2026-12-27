import ollama
from search import search
from query_filters import extract_filters

MODEL = "gemma4:e2b"   # use whatever tag you pulled

SYSTEM = """You answer questions about central bank policy statements.
Use ONLY the numbered sources below. Cite them like [1] after each claim.
If the sources do not contain the answer, say you don't know.
Explain what the statements say. Never give trading or investment advice."""


def ask(question, **filters):

    filters = extract_filters(question)
    print("Filters:", filters)

    banks = filters.pop("banks", None) or [None]
    sources = []
    for bank in banks:
        sources += search(question, k=3, bank=bank, **filters)

    if not sources:
        sources = search(question)
    
    context = "\n\n".join(
        f"[{n}] {c['bank']}, {c['date']}\n{c['text']}"
        for n, c in enumerate(sources, start=1)
    )
    reply = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Sources: \n{context}\n\nQuestion: {question}"},
        ],
        options={"num_ctx":4096, "num_gpu":0},
    )
    return reply["message"]["content"], sources


if __name__ == "__main__":
    question = input("Ask: ")
    answer, sources = ask(question)
    print(answer)
    for n, c in enumerate(sources, start=1):
        print(f"[{n}] {c['bank']} {c['date']} {c['url']}")