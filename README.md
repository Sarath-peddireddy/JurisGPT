## Law Query Agent

A legal query system with retrieval‑augmented generation (RAG) that produces structured legal analysis, context, punishments/fines, and a downloadable PDF. The main LLM is a fine‑tuned Hugging Face endpoint, with seamless interoperability across the stack.

### Architecture
- Data ingestion from PDFs in `backend/data`
- Embedding with Sentence‑Transformers and storage in FAISS `backend/vectorstore/faiss_index`
- Hybrid retrieval (vector search + BM25 rerank)
- Generation via fine‑tuned LLM, with web search enrichment and PDF export to `backend/pdfs`

### Tech Stack (Backend)
- FastAPI
- Pydantic v2, pydantic‑settings
- LangChain 0.3 (core, community)
- Fine‑tuned LLM: `langchain-huggingface` HuggingFaceEndpoint (TinyLlama CUAD QLoRA)
- Embeddings: `sentence-transformers`
- Vector store: FAISS
- Retrieval: Hybrid BM25 (`rank_bm25`) + vector similarity
- Web search: SerpAPI
- PDF: `pypdf`, `fpdf`
- Env/config: `python-dotenv`, `certifi`

### Frontend (brief)
- React + TypeScript, MUI, Axios

## Setup

### Python (Conda)
```bash
conda create -n lawqueryagent python=3.11 -y
conda activate lawqueryagent
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Environment
Create `backend/.env`:
```
OPENAI_API_KEY=sk-...
SERPAPI_API_KEY=...
HUGGINGFACEHUB_API_TOKEN=...
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
VECTOR_DB_PATH=vectorstore
```

### Run
From repo root:
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

PDFs are generated into `backend/pdfs`.

## RAG Flow
1. Load PDFs from `backend/data`, split into chunks
2. Embed chunks and persist FAISS index under `backend/vectorstore/faiss_index`
3. Retrieve top candidates via vector search, rerank with BM25
4. Generate structured answer using the fine‑tuned model
5. Optionally merge with web search context
6. Render a PDF of the final answer

## Prompting and Links
Prompts enforce absolute URLs and strict Markdown link format `[Source](https://domain/path)` to ensure links are clickable. Sources are deduplicated and validated.

## Key Learnings
- Finetuning: QLoRA adapters on compact models can specialize for legal tasks while remaining lightweight for inference
- RAG: Hybrid BM25 + vector retrieval improves factual grounding and reduces hallucinations
- FastAPI: Clear dependency boundaries, startup initialization for vector stores, strict Pydantic models
- Prompt engineering: Explicit constraints for link formatting (absolute http/https) produce clickable references
- Persistence: Reusing FAISS across runs avoids recomputation and speeds startup
- Robustness: Fallback LLM path improves reliability under upstream failures

## Troubleshooting
- Missing env vars: ensure keys are in `backend/.env` (loaded by `backend/config.py`)
- Import errors: run from project root (`uvicorn backend.main:app ...`)
- Rebuild index: delete `backend/vectorstore/faiss_index` to force a fresh FAISS build

## License
MIT
