# Federated Learning RAG System

A production-style Retrieval-Augmented Generation (RAG) system built over a corpus of
federated learning research papers. Implements hybrid dense + sparse retrieval,
cross-encoder reranking, Gemini-powered generation, and a Streamlit UI.

---

## Architecture

```
PDFs → DataIngestor → Chunking → Embeddings →
Pinecone Serverless → Hybrid Retrieval (Dense + BM25) → Top-25 Candidates →
Cross-Encoder Reranking → Top-5 Chunks → Gemini Generation →
Answer + Citations → Streamlit UI
```

## Project Structure

```
rag_project/
├── src/rag/
│   ├── config.py        # All settings (reads from .env)
│   ├── ingest.py        # PDF/text loading + metadata extraction
│   ├── chunking.py      # Fixed-size and semantic chunking strategies
│   ├── embeddings.py    # OpenAI / HuggingFace BGE embeddings
│   ├── vectorstore.py   # Pinecone Serverless connection + upsert
│   ├── retrieval.py     # Dense, sparse (BM25), hybrid, and reranking
│   ├── generation.py    # Gemini LLM answer generation
│   ├── pipeline.py      # Orchestrator (build_index + answer_question)
│   └── evaluation.py    # 10-question eval suite with metrics
├── app/streamlit_app.py # Streamlit UI
├── scripts/
│   ├── build_index.py   # One-time indexing job
│   └── run_eval.py      # Evaluation runner
├── tests/
│   ├── test_chunking.py # Chunking unit tests (no API calls)
│   └── test_retrieval.py# Retrieval unit tests (no API calls)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_chunking_and_retrieval.ipynb
│   └── 03_evaluation.ipynb
├── data/
│   ├── raw/             # Place PDF files here
│   ├── processed/       # Auto-generated corpus cache
│   └── eval/            # Evaluation questions + results
└── reports/final_report.md
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
# Edit .env and fill in your actual API keys
```

Required keys:
| Variable | Purpose |
|---|---|
| `GOOGLE_API_KEY` | Gemini LLM (generation) |
| `OPENAI_API_KEY` | text-embedding-3-small (embeddings) |
| `PINECONE_API_KEY` | Pinecone Serverless (vector store) |

### 3. Add your PDF documents

Place PDF files in `data/raw/`. The included corpus covers:
- `5551_Communication_Efficient_F.pdf`
- `FedCode.pdf`
- `FedZip.pdf`
- `Fedsparse.pdf`
- `Reducing Communication Overhead in FL.pdf`

---

## Usage

### Build the index (run once)

```bash
# Default: fixed-size chunking, reads from data/raw/
python scripts/build_index.py

# Custom data directory or semantic chunking
python scripts/build_index.py --data-dir path/to/pdfs --chunk-strategy semantic
```

### Launch the Streamlit UI

```bash
streamlit run app/streamlit_app.py
```

The sidebar provides:
- **Alpha slider** (0 = pure BM25, 1 = pure dense)
- **Rerank toggle** to compare pre/post reranking results
- **Top-k controls** for retrieval candidates and final chunks

### Run the evaluation suite

```bash
python scripts/run_eval.py

# Save to a custom path
python scripts/run_eval.py --output my_results.csv
```

Results are saved to `data/eval/results.csv`.

### Run unit tests

```bash
python -m pytest tests/ -v
```

Tests do **not** require any API keys or internet access.

---

## Configuration

All settings live in `src/rag/config.py` and are loaded from `.env`:

| Setting | Default | Description |
|---|---|---|
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Swap to `bge-large-en` for local embeddings |
| `LLM_PROVIDER` | `gemini` | Set to `openai` or `anthropic` to swap LLM |
| `LLM_MODEL` | `gemini-1.5-flash` | Gemini model name |
| `HYBRID_ALPHA` | `0.5` | Dense/sparse retrieval weight |
| `TOP_K_RETRIEVE` | `25` | Candidates from hybrid retrieval |
| `TOP_K_RERANK` | `5` | Chunks passed to LLM after reranking |
| `CHUNK_SIZE` | `512` | Characters per chunk |
| `CHUNK_OVERLAP` | `75` | Character overlap between chunks |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local cross-encoder |

---

## Swapping Models

**LLM**: Change `LLM_PROVIDER` and `LLM_MODEL` in `.env`:
```
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o
```

**Embeddings**: Change `EMBEDDING_MODEL` in `.env`:
```
EMBEDDING_MODEL=bge-large-en   # runs locally, no OPENAI_API_KEY needed
```
> ⚠️ If you change the embedding model after building the index, you must rebuild the
> index (delete the Pinecone index and re-run `build_index.py`).

---

## Extensions / Possible Improvements

- **WebBaseLoader**: Loading web pages is not implemented. To add it, extend `DataIngestor.load_documents()` with a third branch using `langchain_community.document_loaders.WebBaseLoader`.
- **Strategy C (parent-document retrieval)**: Stub exists in `chunking.py`. See docstring for implementation approach using `ParentDocumentRetriever`.
- **SPLADE**: Can replace BM25 in `retrieval.sparse_retrieve()` for improved sparse retrieval.
- **Cohere Rerank**: Replace the cross-encoder in `retrieval.rerank()` with the Cohere Rerank API for cloud-based reranking (requires `COHERE_API_KEY`).
