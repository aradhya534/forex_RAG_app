# Central Bank RAG Assistant

A local retrieval-augmented generation (RAG) app that answers questions about US Federal Reserve (FOMC) and European Central Bank (ECB) monetary policy statements with inline source citations.

[ADD SCREENSHOT]

## What It Does

This project is a foundation for a forex research tool. It explains what official central bank policy statements say and gives **no** trading or investment advice.

- **Local end-to-end pipeline:** Runs embeddings and LLM inference locally without external API keys.
- **Data covered:** 5 FOMC statements (June–Dec 2026) and 5 ECB monetary policy decisions (Apr–Oct 2026), scraped from official central bank websites.
- **Hybrid search:** Combines semantic vector search and BM25 keyword search using reciprocal rank fusion (RRF).
- **Grounded answers:** Extracts a bank list and date filters from the question (searching each matched bank separately for comparisons), cites retrieved passages as `[1]`, `[2]`, and instructs the model to say it does not know when the sources do not contain the answer.

## Architecture

```text
data/urls.txt
     │
     ▼
src/collect.py        (requests + BeautifulSoup: fix encoding, strip clutter, YYYY-MM-DD dates)
     │
     ▼
data/raw_data.json
     │
     ▼
src/chunk.py          (paragraph groups ~200 words + bank, date, URL metadata)
     │
     ▼
data/chunks.jsonl ──► src/make_vectors.py  (Qwen3-Embedding-0.6B via sentence-transformers)
     │                        │
     │                        ▼
     │                 data/vectors.npy
     │                        │
     └──────────┬─────────────┘
                ▼
          src/index.py        (persistent ChromaDB store at data/chroma)
                │
                ▼
Question ──► src/query_filters.py  (Ollama JSON extraction -> validated banks list & date range)
                │
                ▼
          src/search.py       (ChromaDB semantic + BM25 keyword -> reciprocal rank fusion)
                │
                ▼
          src/ask.py          (per-bank search -> Ollama gemma4:e2b -> cited answer [1], [2] + URLs)
```

## Example Questions

Run `python src\ask.py` and enter a question at the `Ask:` prompt.

| Question | Filters Extracted | Actual Output |
| :--- | :--- | :--- |
| `Who voted against the Fed in October 2026?` | `{'after': '2026-10-01', 'before': '2026-10-31'}` | Lisa D. Cook and Beth M. Hammack voted against the monetary policy action at the Federal Open Market Committee meeting on October 28, 2026 [1].<br><br>`[1]` Federal Reserve (2026-10-28) |
| `Why did the ECB raise rates in September?` | `{'after': '2026-09-01', 'before': '2026-09-30'}` | The Governing Council of the European Central Bank raised the three key ECB interest rates by 25 basis points [1, 2]. This decision was taken primarily because the conflict in the Middle East continues to generate inflation pressures, and inflation is expected to remain well above the 2% target for an extended period [2]. ...<br><br>`[1]` ECB (2026-09-10), `[2]` ECB (2026-09-10) |
| `What is inflation?` | `{}` | The statements discuss inflation primarily in the context of monetary policy targets and the factors influencing inflation within the Euro area. The European Central Bank is committed to setting monetary policy to ensure that inflation stabilizes at its 2% target in the medium term [2, 3]. ... (lists headline/core projections, Middle East energy price drivers, and second-round effects)<br><br>`[1]` ECB (2026-06-11), `[2]` ECB (2026-06-11), `[3]` ECB (2026-04-30) |

*Note: Outputs captured directly from running `ask()` locally with `gemma4:e2b` on CPU (long answers shortened with `...`). In Q1 and Q2 above, `banks` was not extracted due to a typo in the prompt line of `src/query_filters.py` (`- "bank": - "banks":`).*

## Tech Stack

- **Language:** Python
- **Scraping & Cleaning:** `requests`, `beautifulsoup4` (`lxml`)
- **Embeddings:** `sentence-transformers` with `Qwen/Qwen3-Embedding-0.6B`
- **Vector Store:** ChromaDB (persistent local client, cosine distance)
- **Keyword Search:** `rank_bm25` (`BM25Okapi`)
- **Local LLM:** Ollama (`gemma4:e2b`)

## Setup (Windows PowerShell)

1. **Create and activate a virtual environment**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install Python dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Install Ollama and pull the model**
   Install Ollama from [ollama.com](https://ollama.com/), then run:
   ```powershell
   ollama pull gemma4:e2b
   ```

4. **Prepare URLs and run the pipeline in order**
   Because `data/` is gitignored, ensure `data\urls.txt` lists the FOMC and ECB statement URLs (one per line), then run:
   ```powershell
   python src\collect.py
   python src\chunk.py
   python src\make_vectors.py
   python src\index.py
   python src\ask.py
   ```

## Project Structure

```text
forex_RAG_app/
├── data/                    # Gitignored local data artifacts
│   ├── urls.txt             # Official FOMC & ECB press release URLs
│   ├── raw_data.json        # Cleaned statements (output of collect.py)
│   ├── chunks.jsonl         # Chunked text + metadata (output of chunk.py)
│   ├── vectors.npy          # Precomputed embeddings (output of make_vectors.py)
│   └── chroma/              # Persistent ChromaDB index (output of index.py)
├── src/
│   ├── collect.py           # Scraper for Fed and ECB statements
│   ├── chunk.py             # Paragraph chunker (~200 words/chunk)
│   ├── make_vectors.py      # Generates normalized Qwen3 embeddings
│   ├── index.py             # Upserts chunks and vectors into ChromaDB
│   ├── query_filters.py     # LLM filter extraction + Python validation
│   ├── search.py            # Hybrid semantic + BM25 search with RRF
│   └── ask.py               # Interactive CLI Q&A with Ollama citations
├── requirements.txt
└── README.md
```

## Known Limitations

- **Small dataset:** Only 10 documents are currently indexed (5 FOMC, 5 ECB).
- **Small local model:** `gemma4:e2b` can occasionally cite the wrong source number or blend details across sources when filters are missing or broad.
- **Comparison questions needed multi-bank filtering:** Earlier single-bank filtering missed cross-bank comparisons, so `src/query_filters.py` now extracts a `banks` list and `src/ask.py` retrieves per bank (`k=3` each); edge cases where the small model omits a bank can still occur.
- **CPU-only inference:** Ollama calls are explicitly run with `num_gpu=0` because GPU inference crashed on my machine, so responses are slower than GPU-accelerated setups.

## Roadmap

- [ ] Build an evaluation set comparing retrieval hit-rate (hybrid vs. semantic-only)
- [ ] Expose a FastAPI endpoint
- [ ] Add a Streamlit UI
- [ ] Add unit and integration tests with `pytest`
- [ ] Containerize with Docker
- [ ] Set up GitHub Actions CI
- [ ] Add a EUR/USD price lookup tool linked to my separate forex project

## Disclaimer

This project is for educational and research purposes only. It summarizes publicly available central bank statements and does **not** constitute financial, trading, or investment advice.
