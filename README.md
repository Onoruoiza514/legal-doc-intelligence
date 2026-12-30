# Legal/Finance Document Intelligence

A production-style **retrieval-augmented generation (RAG) system** that answers natural-language questions over real SEC 10-K filings — with source citations, multi-turn memory, and honest abstention when the documents don't contain the answer. 100% local: no API keys, no cloud, zero inference cost.

Built on an 8GB-RAM laptop with no GPU.

## Why this repo exists

Most RAG demos stop at `vectorstore.similarity_search()`. This project is built the way a real client system would be: versioned corpus ingestion, a golden-set evaluation harness, eval-driven tuning, and both an API and a chat UI on top.

## Architecture

```
SEC EDGAR 10-K filings (5 companies)
        |
        v
  fetch_corpus.py          # download from SEC EDGAR (public domain)
        |
        v
  ingest.py                # clean HTML -&gt; 800-char overlapping chunks
        |                  # -&gt; nomic-embed-text embeddings -&gt; ChromaDB (3,763 chunks)
        v
  query.py                 # embed question -&gt; cosine top-5 retrieval
        |                  # -&gt; qwen2.5:3b with citation + abstention prompt rules
        v
  +-------------------+--------------------+
  |                   |                    |
api.py (FastAPI)   eval.py            chat.py (Streamlit)
REST /ask + docs   eval harness       multi-turn chat UI
```

- **LLM:** qwen2.5:3b via Ollama (CPU inference), temperature 0.2
- **Embeddings:** nomic-embed-text (768-dim, local)
- **Vector store:** ChromaDB (persistent, cosine)
- **API:** FastAPI + auto-generated Swagger docs at `/docs`
- **UI:** Streamlit chat with per-answer source viewer

## Evaluation results (golden set: 10 answerable + 4 unanswerable questions)

| Metric | v1 | v2 |
|---|---|---|
| Retrieval hit rate (expected filing in top-5) | 100% | 100% |
| Citation accuracy | 100% | 100% |
| Keyword coverage (proxy for faithfulness) | 70% | **80%** |
| Abstention rate (correct refusals) | 100% | 100% |

**v1 → v2 change:** diagnosed answer-phrasing variance (not retrieval failure) via per-question eval rows; fixed by lowering generation temperature to 0.2 and adding a prompt rule forcing exact document terminology. See `eval/eval_report_v1.json` vs `eval/eval_report.json`.

Known limitation: keyword coverage is a lexical proxy, not full faithfulness scoring; one answerable question still misses expected terminology on a 3B CPU model.

## Run it

Requires: Python 3.10+, [Ollama](https://ollama.com) with `qwen2.5:3b` and `nomic-embed-text`.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

ollama serve &                 # or just launch the Ollama app
python fetch_corpus.py         # ~30 MB of 10-K filings -&gt; data/raw_docs/
python ingest.py               # ~10-30 min on CPU (embeds 3,763 chunks, rerunnable/skips done)

python query.py                # CLI Q&A
python eval.py                 # golden-set evaluation -&gt; eval/eval_report.json
uvicorn api:app --port 8000    # REST API, docs at http://127.0.0.1:8000/docs
streamlit run chat.py          # chat UI at http://localhost:8501
```

`data/raw_docs/` and `data/chroma/` are generated, not committed — the pipeline is fully reproducible from `fetch_corpus.py`.

## Project layout

| File | Purpose |
|---|---|
| `fetch_corpus.py` | Download latest 10-Ks from SEC EDGAR |
| `ingest.py` | Clean → chunk (800 chars / 150 overlap) → embed → ChromaDB |
| `query.py` | Retrieval + generation with citation & abstention rules |
| `eval.py` + `eval/golden_set.json` | Golden-set harness + versioned reports |
| `api.py` | FastAPI service (`/health`, `/ask`) |
| `chat.py` | Streamlit multi-turn chat UI |

## Roadmap

- [ ] Hybrid retrieval (BM25 + vector) for keyword-heavy queries
- [ ] LLM-as-judge faithfulness scoring in the eval harness
- [ ] Reranker for top-k precision