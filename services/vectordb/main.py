"""
Vector DB Service - Vector storage and retrieval with ChromaDB or Pinecone.

Microservice responsible for:
- Storing document embeddings
- Similarity search / retrieval
- Managing document indexes

Provider switching via VECTOR_DB_PROVIDER env var: "chroma" | "pinecone"
"""
import os
import hashlib
import shutil
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

# ─── Configuration ───────────────────────────────────────────
VECTOR_DB_PROVIDER = os.getenv("VECTOR_DB_PROVIDER", "chroma")  # "chroma" or "pinecone"

# Pinecone settings
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "doc-rag")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")

# ChromaDB settings
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "/app/data/chroma_db")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "pdf_documents")

# Embedding settings
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_DIMENSION = 384  # all-MiniLM-L6-v2
TOP_K = int(os.getenv("TOP_K", "5"))

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s")
logger = logging.getLogger("vectordb_service")


# ─── Pydantic Models ────────────────────────────────────────

class ChunkRequest(BaseModel):
    chunks: List[Dict[str, Any]]
    source_filename: str

class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=20)

class SearchResult(BaseModel):
    text: str
    score: float
    metadata: Dict[str, Any] = {}

class SearchResponse(BaseModel):
    results: List[SearchResult]
    query: str

class DeleteRequest(BaseModel):
    source_filename: str

class StatsResponse(BaseModel):
    total_vectors: int
    provider: str
    index_name: str
    dimension: int
    sources: List[str] = []


# ─── Embedding Model (shared by both providers) ─────────────

embeddings = None

def get_embeddings():
    """Lazy-load embedding model with cache corruption recovery."""
    global embeddings
    if embeddings is not None:
        return embeddings

    import shutil
    cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
    model_cache = os.path.join(cache_dir, f"models--sentence-transformers--{EMBEDDING_MODEL}")

    for attempt in range(2):
        try:
            logger.info(f"Loading embedding model: {EMBEDDING_MODEL} (attempt {attempt + 1})")
            embeddings = HuggingFaceEmbeddings(
                model_name=EMBEDDING_MODEL,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True}
            )
            logger.info(f"Embedding model ready: {EMBEDDING_MODEL}")
            return embeddings
        except Exception as e:
            logger.warning(f"Embedding model load failed (attempt {attempt + 1}): {e}")
            if attempt == 0 and os.path.exists(model_cache):
                logger.info(f"Clearing corrupted model cache: {model_cache}")
                shutil.rmtree(model_cache, ignore_errors=True)
            else:
                raise


# ─── Provider Interface ─────────────────────────────────────

class VectorDBProvider(ABC):
    """Abstract interface for vector DB providers."""

    @abstractmethod
    def init(self) -> bool: ...

    @abstractmethod
    def store(self, texts: List[str], metadatas: List[dict], source: str) -> int: ...

    @abstractmethod
    def search(self, query: str, top_k: int) -> List[SearchResult]: ...

    @abstractmethod
    def delete_by_source(self, source: str) -> None: ...

    @abstractmethod
    def clear(self) -> None: ...

    @abstractmethod
    def stats(self) -> StatsResponse: ...

    @abstractmethod
    def is_ready(self) -> bool: ...


# ─── ChromaDB Provider ──────────────────────────────────────

class ChromaProvider(VectorDBProvider):
    def __init__(self):
        self._client = None
        self._collection = None

    def init(self) -> bool:
        try:
            import chromadb

            persist_dir = Path(CHROMA_PERSIST_DIR)
            persist_dir.mkdir(parents=True, exist_ok=True)

            self._client = chromadb.PersistentClient(path=str(persist_dir))
            self._collection = self._client.get_or_create_collection(
                name=CHROMA_COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"}
            )
            count = self._collection.count()
            logger.info(
                f"ChromaDB ready | dir={persist_dir} | "
                f"collection={CHROMA_COLLECTION_NAME} | vectors={count}"
            )
            return True
        except Exception as e:
            logger.error(f"ChromaDB init failed: {e}")
            return False

    def is_ready(self) -> bool:
        return self._collection is not None

    def store(self, texts: List[str], metadatas: List[dict], source: str) -> int:
        vectors = get_embeddings().embed_documents(texts)
        ids = []
        for i, meta in enumerate(metadatas):
            raw = f"{source}::page{meta.get('page', 0)}::chunk{i}"
            ids.append(hashlib.md5(raw.encode()).hexdigest())

        # ChromaDB upsert
        self._collection.upsert(
            ids=ids,
            embeddings=vectors,
            documents=texts,
            metadatas=[
                {
                    "source": source,
                    "page": meta.get("page", 0),
                    **{k: v for k, v in meta.items()
                       if k not in ("text", "source", "page")
                       and isinstance(v, (str, int, float, bool))}
                }
                for meta in metadatas
            ]
        )
        return len(ids)

    def search(self, query: str, top_k: int) -> List[SearchResult]:
        query_vector = get_embeddings().embed_query(query)
        results = self._collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        out = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            # ChromaDB returns cosine distance; convert to similarity
            score = 1 - dist
            out.append(SearchResult(text=doc, score=score, metadata=meta))
        return out

    def delete_by_source(self, source: str) -> None:
        self._collection.delete(where={"source": source})

    def clear(self) -> None:
        # Fastest way: delete and recreate collection
        self._client.delete_collection(CHROMA_COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

    def stats(self) -> StatsResponse:
        count = self._collection.count()
        # Get unique sources
        sources = []
        if count > 0:
            try:
                all_meta = self._collection.get(include=["metadatas"])
                sources = sorted(set(
                    m.get("source", "") for m in all_meta["metadatas"] if m
                ))
            except:
                pass
        return StatsResponse(
            total_vectors=count,
            provider="chroma",
            index_name=CHROMA_COLLECTION_NAME,
            dimension=EMBEDDING_DIMENSION,
            sources=sources
        )


# ─── Pinecone Provider ──────────────────────────────────────

class PineconeProvider(VectorDBProvider):
    def __init__(self):
        self._pc = None
        self._index = None

    def init(self) -> bool:
        if not PINECONE_API_KEY:
            logger.warning("PINECONE_API_KEY not set!")
            return False
        try:
            from pinecone import Pinecone, ServerlessSpec

            self._pc = Pinecone(api_key=PINECONE_API_KEY)
            existing = [idx.name for idx in self._pc.list_indexes()]

            if PINECONE_INDEX_NAME not in existing:
                logger.info(f"Creating Pinecone index: {PINECONE_INDEX_NAME}")
                self._pc.create_index(
                    name=PINECONE_INDEX_NAME,
                    dimension=EMBEDDING_DIMENSION,
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud=PINECONE_CLOUD, region=PINECONE_REGION
                    )
                )

            self._index = self._pc.Index(PINECONE_INDEX_NAME)
            stats = self._index.describe_index_stats()
            logger.info(
                f"Pinecone ready | index={PINECONE_INDEX_NAME} | "
                f"vectors={stats.total_vector_count}"
            )
            return True
        except Exception as e:
            logger.error(f"Pinecone init failed: {e}")
            return False

    def is_ready(self) -> bool:
        return self._index is not None

    def store(self, texts: List[str], metadatas: List[dict], source: str) -> int:
        vectors = get_embeddings().embed_documents(texts)
        upsert_data = []
        for i, (text, vec, meta) in enumerate(zip(texts, vectors, metadatas)):
            raw = f"{source}::page{meta.get('page', 0)}::chunk{i}"
            cid = hashlib.md5(raw.encode()).hexdigest()
            pinecone_meta = {
                "text": text[:3000],
                "source": source,
                "page": meta.get("page", 0),
                **{k: v for k, v in meta.items()
                   if k not in ("text", "source", "page")
                   and isinstance(v, (str, int, float, bool))}
            }
            upsert_data.append((cid, vec, pinecone_meta))

        batch_size = 100
        total = 0
        for i in range(0, len(upsert_data), batch_size):
            batch = upsert_data[i:i + batch_size]
            self._index.upsert(vectors=batch)
            total += len(batch)
        return total

    def search(self, query: str, top_k: int) -> List[SearchResult]:
        query_vector = get_embeddings().embed_query(query)
        results = self._index.query(
            vector=query_vector, top_k=top_k, include_metadata=True
        )
        out = []
        for match in results.matches:
            out.append(SearchResult(
                text=match.metadata.get("text", ""),
                score=match.score,
                metadata={k: v for k, v in match.metadata.items() if k != "text"}
            ))
        return out

    def delete_by_source(self, source: str) -> None:
        self._index.delete(filter={"source": {"$eq": source}})

    def clear(self) -> None:
        self._index.delete(delete_all=True)

    def stats(self) -> StatsResponse:
        stats = self._index.describe_index_stats()
        return StatsResponse(
            total_vectors=stats.total_vector_count,
            provider="pinecone",
            index_name=PINECONE_INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            sources=[]
        )


# ─── Provider Factory ───────────────────────────────────────

def create_provider() -> VectorDBProvider:
    if VECTOR_DB_PROVIDER == "pinecone":
        logger.info("Using Pinecone vector DB")
        return PineconeProvider()
    else:
        logger.info("Using ChromaDB vector DB")
        return ChromaProvider()


provider: VectorDBProvider = create_provider()


# ─── FastAPI App ─────────────────────────────────────────────

app = FastAPI(
    title="Vector DB Service",
    description="Vector storage and retrieval (ChromaDB / Pinecone)",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup():
    get_embeddings()  # Pre-load embedding model (with cache recovery)
    provider.init()


@app.get("/health")
async def health():
    return {
        "status": "healthy" if provider.is_ready() else "degraded",
        "service": "vectordb",
        "provider": VECTOR_DB_PROVIDER,
        "connected": provider.is_ready()
    }


@app.post("/store")
async def store_chunks(request: ChunkRequest):
    if not provider.is_ready():
        raise HTTPException(status_code=503, detail="Vector DB not initialized")
    try:
        texts = [c["text"] for c in request.chunks]
        metas = [c.get("metadata", {}) for c in request.chunks]
        logger.info(f"Embedding {len(texts)} chunks from '{request.source_filename}'...")
        stored = provider.store(texts, metas, request.source_filename)
        logger.info(f"Stored {stored} vectors from '{request.source_filename}'")
        return {
            "message": f"Stored {stored} chunks",
            "source": request.source_filename,
            "chunks_stored": stored
        }
    except Exception as e:
        logger.error(f"Store failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    if not provider.is_ready():
        raise HTTPException(status_code=503, detail="Vector DB not initialized")
    try:
        results = provider.search(request.query, request.top_k)
        logger.info(f"Search: '{request.query[:50]}' -> {len(results)} results")
        return SearchResponse(results=results, query=request.query)
    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/delete")
async def delete_by_source(request: DeleteRequest):
    if not provider.is_ready():
        raise HTTPException(status_code=503, detail="Vector DB not initialized")
    try:
        provider.delete_by_source(request.source_filename)
        logger.info(f"Deleted vectors for: {request.source_filename}")
        return {"message": f"Deleted vectors for '{request.source_filename}'"}
    except Exception as e:
        logger.error(f"Delete failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/clear")
async def clear_all():
    if not provider.is_ready():
        raise HTTPException(status_code=503, detail="Vector DB not initialized")
    try:
        provider.clear()
        logger.info("Cleared all vectors")
        return {"message": "All vectors deleted"}
    except Exception as e:
        logger.error(f"Clear failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    if not provider.is_ready():
        return StatsResponse(
            total_vectors=0,
            provider=VECTOR_DB_PROVIDER,
            index_name=CHROMA_COLLECTION_NAME if VECTOR_DB_PROVIDER == "chroma" else PINECONE_INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            sources=[]
        )
    try:
        return provider.stats()
    except Exception as e:
        logger.error(f"Stats failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
