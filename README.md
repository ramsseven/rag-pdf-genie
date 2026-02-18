# PDF RAG System

AI-powered question-answering for PDF documents using a **microservices architecture**.

**LangChain** for LLM/embedding orchestration, **Groq** (cloud) or **LM Studio** (local) for LLM inference, **ChromaDB** (local) or **Pinecone** (cloud) for vector storage, **React** frontend — all via **Docker Compose**.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  Frontend  (React + Vite + nginx)      http://localhost      │
│  Upload PDFs · Chat · Stats panel                            │
└────────────────────┬────────────────────────────────────────┘
                     │  /api/* proxied by nginx
┌────────────────────▼────────────────────────────────────────┐
│  API Gateway  (FastAPI)               http://localhost:8000   │
│  PDF chunking · Orchestration · Stats                        │
└──────┬──────────────────────────────┬───────────────────────┘
       │                              │
┌──────▼──────────┐       ┌───────────▼──────────┐
│  VectorDB        │       │  LLM Service          │
│  ChromaDB or     │       │  Groq  or  LM Studio  │
│  Pinecone        │       │  (llama-3.1-8b-instant)│
│  port 8001       │       │  port 8002             │
└─────────────────┘       └────────────────────────┘
```

### Services

| Service | Port | Description |
|---------|------|-------------|
| `frontend` | 80 | React app served by nginx, reverse-proxies `/api/*` to gateway |
| `api_gateway` | 8000 | REST API — PDF upload/chunking, query orchestration, stats |
| `vectordb` | 8001 | Vector storage & retrieval (ChromaDB or Pinecone), local embeddings (all-MiniLM-L6-v2) |
| `llm` | 8002 | LLM inference — Groq or LM Studio via `LLM_PROVIDER` env var |

### LLM Provider Switching

Both providers expose OpenAI-compatible APIs, so the service uses `ChatOpenAI` for both:

| Provider | `LLM_PROVIDER` | Model | Requires |
|----------|----------------|-------|----------|
| **Groq** (cloud) | `groq` | `llama-3.1-8b-instant` | `GROQ_API_KEY` |
| **LM Studio** (local) | `lmstudio` | any loaded model | LM Studio running on port 1234 |

### Vector DB Provider Switching

Switch between local (ChromaDB) and cloud (Pinecone) vector storage via `VECTOR_DB_PROVIDER`:

| Provider | `VECTOR_DB_PROVIDER` | Storage | Requires |
|----------|---------------------|---------|----------|
| **ChromaDB** (local) | `chroma` | Persistent Docker volume | Nothing (default) |
| **Pinecone** (cloud) | `pinecone` | Serverless cloud index | `PINECONE_API_KEY` |

---

## Prerequisites

- **Docker** & **Docker Compose**
- **Groq API key** — [console.groq.com](https://console.groq.com) (free tier available)  
  *or* **LM Studio** running locally
- **Pinecone API key** — [pinecone.io](https://www.pinecone.io) (free tier) — *only if using `VECTOR_DB_PROVIDER=pinecone`*
- ChromaDB works out-of-the-box with no API keys (default provider)

---

## Quick Start

### 1. Configure environment

```bash
cp .env.example .env
```

Edit `.env` — set at minimum:
```dotenv
GROQ_API_KEY=gsk_your_key_here
# ChromaDB is the default vector store — no API key needed
# For Pinecone instead:
# VECTOR_DB_PROVIDER=pinecone
# PINECONE_API_KEY=your_pinecone_key_here
```

For LM Studio instead of Groq:
```dotenv
LLM_PROVIDER=lmstudio
```

### 2. Build and run

```bash
# Production
docker compose up --build -d

# Development (hot-reload on service code changes)
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build
```

### 3. Access

- **Frontend:** http://localhost
- **API docs:** http://localhost:8000/docs

Upload PDFs via the UI and start chatting.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Service info and version |
| `GET` | `/health` | Health check |
| `GET` | `/status` | System status (services, vector DB, LLM provider) |
| `POST` | `/upload` | Upload and process a PDF |
| `POST` | `/query` | RAG query with chat history |
| `GET` | `/pdfs` | List uploaded PDFs |
| `DELETE` | `/pdfs/{filename}` | Delete a PDF and its vectors |
| `POST` | `/clear` | Clear vector DB (optional: all data) |
| `GET` | `/stats` | Chat statistics (queries, tokens, times, session duration) |
| `POST` | `/stats/reset` | Reset statistics |

### Example

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is this document about?", "use_conversation": true}'
```

---

## Project Structure

```
doc_rag/
├── .env.example              # Environment variable template
├── docker-compose.yml        # Production (4 containers)
├── docker-compose.dev.yml    # Dev overlay (hot-reload)
│
├── services/
│   ├── api_gateway/          # REST orchestrator
│   │   ├── main.py           # FastAPI — upload, query, stats
│   │   ├── requirements.txt
│   │   └── Dockerfile
│   │
│   ├── vectordb/             # Vector storage service
│   │   ├── main.py           # ChromaDB / Pinecone + HuggingFace embeddings
│   │   ├── requirements.txt
│   │   └── Dockerfile
│   │
│   └── llm/                  # LLM inference service
│       ├── main.py           # Groq / LM Studio provider factory
│       ├── requirements.txt
│       └── Dockerfile
│
├── frontend/                 # React + Vite
│   ├── src/
│   │   ├── components/       # ChatInterface, PDFUpload, StatsPanel, StatusBar
│   │   └── api/client.js     # Axios API client
│   ├── Dockerfile            # Multi-stage: node build → nginx
│   └── nginx.conf            # SPA fallback + /api/ proxy
│
└── data/                     # Mounted as Docker volume
    └── pdfs/                 # Uploaded PDFs
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `groq` | `groq` or `lmstudio` |
| `GROQ_API_KEY` | — | Groq API key (required if provider=groq) |
| `GROQ_MODEL` | `llama-3.1-8b-instant` | Groq model name |
| `LMSTUDIO_BASE_URL` | `http://localhost:1234/v1` | LM Studio server URL |
| `LMSTUDIO_API_KEY` | `lm-studio` | LM Studio API key |
| `LMSTUDIO_MODEL` | `local-model` | LM Studio model name |
| `LLM_TEMPERATURE` | `0.7` | LLM temperature |
| `LLM_MAX_TOKENS` | `1000` | Max output tokens |
| `VECTORDB_SERVICE_URL` | `http://vectordb:8001` | VectorDB service URL (Docker internal) |
| `LLM_SERVICE_URL` | `http://llm:8002` | LLM service URL (Docker internal) |
| `DATA_DIR` | `/app/data` | API gateway data directory |
| `PINECONE_API_KEY` | — | Pinecone API key (required if provider=pinecone) |
| `PINECONE_INDEX_NAME` | `doc-rag` | Pinecone index name |
| `PINECONE_CLOUD` | `aws` | Pinecone cloud provider |
| `PINECONE_REGION` | `us-east-1` | Pinecone region |
| `VECTOR_DB_PROVIDER` | `chroma` | `chroma` or `pinecone` |
| `CHROMA_PERSIST_DIR` | `/app/data/chroma_db` | ChromaDB persistence directory |
| `CHROMA_COLLECTION_NAME` | `pdf_documents` | ChromaDB collection name |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Embedding model (384 dims, runs locally) |
| `CHUNK_SIZE` | `1000` | PDF text chunk size |
| `CHUNK_OVERLAP` | `200` | Chunk overlap |
| `TOP_K` | `5` | Number of similar chunks to retrieve |

---

## Development

### Hot-reload mode

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build
```

Edits to `services/*/main.py` auto-reload. Frontend is rebuilt on container restart.

### View logs

```bash
docker compose logs -f              # all services
docker compose logs -f llm          # single service
```

### Rebuild a single service

```bash
docker compose up --build llm -d
```

---

## Troubleshooting

**Groq API errors**
- Verify key: `curl -H "Authorization: Bearer $GROQ_API_KEY" https://api.groq.com/openai/v1/models`
- Check rate limits at [console.groq.com](https://console.groq.com)

**LM Studio not responding (from Docker)**
- `LMSTUDIO_BASE_URL` must use `http://host.docker.internal:1234/v1` (not `localhost`)
- On **WSL2**, `host.docker.internal` may not work — use the WSL gateway IP instead:  
  `ip route show default | awk '{print $3}'` → e.g. `http://172.25.144.1:1234/v1`
- Ensure LM Studio server is started and bound to `0.0.0.0`

**Pinecone index errors**
- The vectordb service auto-creates the index on first request
- Verify key: check [app.pinecone.io](https://app.pinecone.io)
- Only used when `VECTOR_DB_PROVIDER=pinecone`

**ChromaDB issues**
- Data persisted in Docker volume `chroma_data`
- To reset: `docker compose down -v` (removes all volumes)

**Services not connecting**
- Check `.env` has all required keys
- Verify with `docker compose ps` — all 4 services should be running
- Inspect: `docker compose logs -f api_gateway`

**Slow first startup**
- `all-MiniLM-L6-v2` (~80MB) downloads inside the vectordb container on first run
- Cached in the Docker layer after that
