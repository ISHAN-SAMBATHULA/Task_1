# Week 1 Multi-Strategy RAG Data Ingestion Pipeline (Gemini / Spark + FAISS)

A local-first Retrieval-Augmented Generation (RAG) data ingestion and hybrid retrieval system supporting **five pluggable chunking strategies** (`fixed`, `recursive`, `sentence`, `markdown`, `semantic`), offline strategy comparison (**Chunking Lab** & CLI `--compare` / `--dry-run`), and flexible **Gemini Flash** or **Spark / OpenAI-compatible** API configuration.

| Piece | Implementation |
|---|---|
| **Ingestion** | PDF / DOCX / TXT / MD → multi-strategy chunker (`fixed`, `recursive`, `sentence`, `markdown`, `semantic`) → embeddings → persisted |
| **Chunking Lab** | Offline strategy comparison & chunk inspection in CLI (`--compare`, `--dry-run`) and Streamlit UI with zero API keys |
| **Vector DB** | **FAISS** (`IndexIDMap2` + `IndexFlatIP`, cosine) saved to disk, with **SQLite** holding chunks, strategy metadata, and raw vectors (auto-rebuilds FAISS if lost) |
| **Retrieval** | **Hybrid**: dense (`gemini-embedding-001` or OpenAI-compatible embeddings + FAISS) + sparse (**BM25**), fused with **RRF** or weighted min-max |
| **Generation** | Gemini Flash (`gemini-3.5-flash`, `gemini-3.5-flash-lite`) or Spark / OpenAI-compatible endpoints (streaming), grounded answers with `[n]` citations |
| **Frontend** | Streamlit: provider & model configuration, strategy-aware ingestion, document management, Chat, and offline Chunking Lab |

## Architecture

```
            INGESTION                                         QUERY
 file ─► loader ─► chunker strategy                       question ─► (rewrite follow-up)
           (fixed | recursive | sentence | markdown | semantic)            │
                      │                                         ┌──────────┴──────────┐
                      ▼                                    Dense embed            BM25 (rank-bm25)
         Embed (RETRIEVAL_DOCUMENT)                       RETRIEVAL_QUERY          over all chunks
                      │                                         │                      │
                      ▼                                     FAISS top-N             keyword top-N
      SQLite (text+meta+strategy+vectors)                       └────── RRF / weighted fusion ──────┐
      + faiss.index ← data/index/ (persistent)                                                      ▼
                                                               top-K chunks ─► Gemini / Spark ─► answer + sources
```

## Chunking Strategies

| Strategy | Mechanism | Key Parameters | Best Use Case | API Quota Impact |
|---|---|---|---|---|
| `fixed` | Fixed character-length sliding windows with overlap | `chunk_size`, `chunk_overlap` | Uniform chunk sizes, baseline benchmarking | **1 pass** (final chunks only) |
| `recursive` | Hierarchical separator splitting (`\n\n` → `\n` → `. ` → ` ` → `""`) with overlap | `chunk_size`, `chunk_overlap`, `separators` | General prose, mixed documents, predictable max size | **1 pass** (final chunks only) |
| `sentence` | Sentence-boundary grouping capped by character budget | `sentences_per_chunk`, `sentence_overlap`, `max_chunk_chars` | Clean sentence integrity without mid-sentence cuts | **1 pass** (final chunks only) |
| `markdown` | Code-fence-aware ATX heading splitter with ancestor breadcrumbs | `max_chunk_chars`, `chunk_overlap`, `preserve_headings` | Technical docs, READMEs, structured Markdown notes | **1 pass** (final chunks only) |
| `semantic` | Sliding-window sentence embeddings + cosine-distance percentile breakpoints | `breakpoint_percentile`, `buffer_size`, `min_chunk_chars`, `max_chunk_chars`, `overlap_sentences` | Topic-coherent chunks across long unstructured prose | **2 passes** (sentence windows + final chunks) |

## Project Layout

```
├── app.py                   # Streamlit frontend (Chat + Offline Chunking Lab + Provider UI)
├── ingest.py                # CLI: ingest / compare / dry-run / list / delete
├── query.py                 # CLI: ask questions (Gemini or Spark/OpenAI-compatible)
├── requirements.txt
├── .env.example             # copy to .env
├── rag/
│   ├── config.py            # Settings (env + defaults, Gemini Flash & Spark support)
│   ├── gemini_client.py     # GeminiClient, OpenAICompatibleClient (SparkClient), create_client
│   ├── loaders.py           # PDF / DOCX / TXT / MD loaders
│   ├── chunking.py          # Chunker protocol, 5 strategies, registry & compare_strategies
│   ├── store.py             # persistent FAISS + SQLite store (with automatic schema migration)
│   ├── retrieval.py         # hybrid retriever (dense + BM25 + RRF/weighted fusion)
│   └── pipeline.py          # IngestionPipeline (ingest, dry_run, preview, compare), RAGPipeline
├── data/sample/rag_overview.md
├── data/index/              # created on real ingest – persistent FAISS + SQLite
├── data/uploads/            # originals uploaded via the UI
└── tests/
    ├── test_offline.py      # offline integration tests (zero API keys needed)
    └── test_chunking.py     # unit tests for all 5 chunking strategies
```

## Setup

**Requirements:** Python 3.10+ and either a Gemini API key (free tier available) or a Spark / OpenAI-compatible API key.

1. **Get an API key**
   - Gemini (free tier): <https://aistudio.google.com/apikey>
   - Or configure a Spark / OpenAI-compatible endpoint (`SPARK_API_KEY`, `SPARK_BASE_URL`, `SPARK_MODEL`).
2. **Create a virtual environment and install dependencies**
   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. **Configure `.env`**
   ```bash
   cp .env.example .env               # Windows: copy .env.example .env
   # edit .env and set GEMINI_API_KEY=... (and/or SPARK_API_KEY=...)
   ```
   (You can also configure API keys, providers, and models directly in the Streamlit sidebar.)
4. **Verify offline (zero API key required)**
   ```bash
   python tests/test_offline.py
   python tests/test_chunking.py
   pytest
   ```
5. **Run the app**
   ```bash
   streamlit run app.py
   ```
   Open <http://localhost:8501> to explore **Chunking Lab (Offline Preview)** right away without keys, or enter an API key in the sidebar to ingest documents and chat.

## Using It

### CLI (`ingest.py` & `query.py`)
```bash
# Offline strategy preview & comparison (no API key, no index files created)
python ingest.py data/sample/rag_overview.md --compare
python ingest.py data/sample --dry-run --strategy recursive --chunk-size 500 --chunk-overlap 50

# Real ingestion (persists to data/index/)
python ingest.py data/sample --strategy markdown
python ingest.py data/sample --strategy fixed --chunk-size 800 --chunk-overlap 100
python ingest.py data/sample --strategy sentence --sentences-per-chunk 4 --sentence-overlap 1
python ingest.py mydoc.pdf --strategy semantic --percentile 85 --force

# Manage indexed documents
python ingest.py --list
python ingest.py --delete rag_overview.md

# Query (uses LLM_PROVIDER from .env: gemini | spark | openai_compatible)
python query.py "How does hybrid retrieval work?" --top-k 5 --alpha 0.5
python query.py "error E-4021" --alpha 0.2 --retrieve-only
```
> If you ingest from the CLI while Streamlit is running, click **↻ Reload index from disk** in the sidebar.

### Streamlit UI
- **API & Model Configuration**: choose `gemini`, `spark`, or `openai_compatible`, select Gemini Flash presets (`gemini-2.5-flash`, `gemini-2.5-flash-lite`, custom) or Spark/OpenAI-compatible credentials + optional embedding model.
- **Ingest documents**: pick a chunking strategy (`semantic`, `recursive`, `markdown`, `sentence`, `fixed`), tune strategy-specific parameters in the expander, and ingest. Changing a file's chunking strategy automatically re-indexes it.
- **Indexed documents**: inspect chunk counts and `[strategy]` tags, or delete documents.
- **Chat**: root-level chat interface with hybrid retrieval, follow-up rewriting, and expandable source citations.
- **🧩 Chunking Lab (Offline Preview)**: switch to Chunking Lab at the top of the page to compare strategies side-by-side and inspect individual chunks on `data/sample/rag_overview.md`, uploaded files, or pasted text—completely offline without any API key.

## Persistence

Everything lives in `data/index/`:

| File | Role |
|---|---|
| `chunks.db` | SQLite – documents, chunk strategy & params metadata, chunk text, raw embeddings (source of truth) |
| `faiss.index` | FAISS index, written atomically after every ingest/delete |

Existing `chunks.db` databases without `chunk_strategy` / `chunk_params` columns are migrated automatically on startup. If `faiss.index` is missing, corrupted, or out of sync with SQLite it is **rebuilt automatically** from stored vectors.

## Configuration (`.env`)

| Variable | Default | Notes |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini`, `spark`, or `openai_compatible` |
| `GEMINI_API_KEY` | – | Required for Gemini generation/embeddings (or fallback embeddings with Spark) |
| `GEMINI_GEN_MODEL` | `gemini-3.5-flash` | e.g. `gemini-3.5-flash`, `gemini-3.5-flash-lite` |
| `GEMINI_EMBED_MODEL` | `gemini-embedding-001` | Gemini embedding model |
| `SPARK_API_KEY` | – | Optional Spark / OpenAI-compatible API key (`OPENAI_API_KEY` fallback) |
| `SPARK_BASE_URL` | `https://spark-api-open.xf-yun.com/v1` | OpenAI-compatible base URL (`OPENAI_BASE_URL` fallback) |
| `SPARK_MODEL` | `lite` | e.g. `lite`, `generalv3.5`, `4.0Ultra` (`OPENAI_MODEL` fallback) |
| `SPARK_EMBED_MODEL` | – | Optional OpenAI-compatible embedding model; blank = use Gemini embeddings |
| `CHUNK_STRATEGY` | `semantic` | Default strategy: `semantic`, `recursive`, `markdown`, `sentence`, `fixed` |
| `CHUNK_SIZE` | `1000` | Target chunk size in characters (`fixed` / `recursive`) |
| `CHUNK_OVERLAP` | `200` | Overlap in characters (`fixed` / `recursive` / `markdown`) |
| `SENTENCES_PER_CHUNK` | `5` | Sentences per chunk (`sentence`) |
| `SENTENCE_OVERLAP` | `1` | Overlapping sentences (`sentence`) |
| `BREAKPOINT_PERCENTILE` | `90.0` | Semantic distance percentile threshold |
| `MIN_CHUNK_CHARS` / `MAX_CHUNK_CHARS` | `300` / `1800` | Min/max chunk character limits |
| `EMBED_DIM` | `768` | **Changing requires deleting `data/index/` and re-ingesting.** |
| `EMBED_BATCH_SIZE` / `EMBED_MIN_INTERVAL` | `32` / `0.7` | Embedding batch size and free-tier throttle interval |
| `DATA_DIR` | `./data` | Location of `index/` and `uploads/` |

## Verification

All unit and integration tests run offline with zero API keys:

```bash
python tests/test_offline.py
python tests/test_chunking.py
pytest
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `429 RESOURCE_EXHAUSTED` persists | Switch to `gemini-3.5-flash-lite`, use a 1-pass chunker (`recursive`/`markdown`), or wait for quota reset. |
| `404 model not found` | Set `GEMINI_GEN_MODEL` / `SPARK_MODEL` to a currently available model ID. |
| "Existing index was built with EMBED_DIM=…" | Match `EMBED_DIM` to the old value, or delete `data/index/` and re-ingest. |
| PDF yields "empty" | It is likely a scanned image PDF – run OCR first (e.g. `ocrmypdf`). |
| `faiss` install fails | Use Python 3.10–3.12 and `pip install faiss-cpu`. |
