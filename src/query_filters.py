import json
from datetime import date, datetime
import ollama
import calendar

MODEL = "gemma4:e2b"
BANKS = {"Federal Reserve", "European Central Bank"}

PROMPT = """Extract search filters from the user's question. Today is {today}.
Return JSON with exactly these keys:
- "bank": - "banks": a list containing "Federal Reserve" and/or "European Central Bank"
  (both when the question compares them or mentions both), or [] if none is mentioned
- "year": 4-digit year as a number, or null
- "month": month number 1-12, or null

Rules:
- Fed, FOMC, US, Powell mean "Federal Reserve".
- ECB, eurozone, euro area, Lagarde mean "European Central Bank".
- If a month is named but no year, use the current year.
- If the question mentions no bank, month or year, use null for that key."""


def extract_filters(question):
    reply = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content":PROMPT.format(today=date.today().isoformat())},
            {"role": "user", "content": question},
        ],
        format="json",
        options={"temperature":0, "num_ctx":2048, "num_gpu":0},
    )
    try:
        raw = json.loads(reply["message"]["content"])
    except json.JSONDecodeError:
        return {}
    if not isinstance(raw, dict):
        return {}

    filters = {}
    banks = raw.get("banks")
    if isinstance(banks, list):
        banks = [b for b in banks if b in BANKS]
        if banks:
            filters["banks"] = banks
    year, month = raw.get("year"), raw.get("month")
    if isinstance(year, int) and 2000 <= year <= 2100:
        if isinstance(month, int) and 1 <= month <= 12:
            last_day = calendar.monthrange(year, month)[1]
            filters["after"] = f"{year}-{month:02d}-01"
            filters["before"] = f"{year}-{month:02d}-{last_day:02d}"
        else:
            filters["after"] = f"{year}-01-01"
            filters["before"] = f"{year}-12-31"
    return filters
if __name__ == "__main__":
    for q in ["Who voted against the Fed in October 2026?",
        "Why did the ECB raise rates in September?",
        "What is inflation?"]:
        print(q, "->", extract_filters(q))