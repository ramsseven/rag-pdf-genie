"""
API Gateway Service - Frontend-facing REST API.

Microservice responsible for:
- PDF upload, processing, chunking
- Orchestrating calls between Vector DB and LLM services
- Chat history & stats management
- Serving as the single entry point for the frontend
"""
import os
import time
import json
import hashlib
from typing import List, Optional, Dict, Any
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

EST = ZoneInfo("America/New_York")

from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import httpx

load_dotenv()

# ─── Configuration ───────────────────────────────────────────
VECTORDB_SERVICE_URL = os.getenv("VECTORDB_SERVICE_URL", "http://localhost:8001")
LLM_SERVICE_URL = os.getenv("LLM_SERVICE_URL", "http://localhost:8002")
DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
PDFS_DIR = DATA_DIR / "pdfs"
STATS_FILE = DATA_DIR / "chat_stats.json"
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# Ensure directories
PDFS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s")
logger = logging.getLogger("api_gateway")


# ─── Models ──────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    chat_history: Optional[List[dict]] = []
    use_conversation: bool = True

class Source(BaseModel):
    page: Optional[int] = None
    source: Optional[str] = None
    content: str = ""

class QueryResponse(BaseModel):
    answer: str
    sources: List[Source] = []
    chat_history: List[dict] = []
    response_time: Optional[float] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None

class PDFUploadResponse(BaseModel):
    message: str
    filename: str
    chunks_created: int
    pages_processed: int

class StatusResponse(BaseModel):
    status: str
    pdfs_indexed: int
    total_chunks: int
    vector_db_exists: bool
    vector_db_provider: Optional[str] = None
    llm_connected: bool
    llm_provider: Optional[str] = None
    llm_model: Optional[str] = None

class ClearDBRequest(BaseModel):
    clear_all: bool = False

class ClearDBResponse(BaseModel):
    message: str
    cleared_items: List[str] = []

class ChatStats(BaseModel):
    total_queries: int = 0
    total_response_time: float = 0.0
    avg_response_time: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    session_start: Optional[str] = None
    last_query_time: Optional[str] = None
    session_duration: Optional[str] = None  # Computed server-side


# ─── Helper: HTTP client for internal service calls ──────────

async def call_service(method: str, url: str, **kwargs) -> dict:
    """Make HTTP call to internal microservice."""
    timeout = httpx.Timeout(120.0, connect=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            response = await getattr(client, method)(url, **kwargs)
            response.raise_for_status()
            return response.json()
        except httpx.ConnectError:
            service_name = "Vector DB" if "8001" in url or "vectordb" in url else "LLM"
            raise HTTPException(
                status_code=503,
                detail=f"{service_name} service is unavailable. Check if it's running."
            )
        except httpx.HTTPStatusError as e:
            raise HTTPException(
                status_code=e.response.status_code,
                detail=e.response.json().get("detail", str(e))
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))


# ─── Stats Management ────────────────────────────────────────

def load_stats() -> ChatStats:
    if STATS_FILE.exists():
        try:
            with open(STATS_FILE, 'r') as f:
                return ChatStats(**json.load(f))
        except Exception:
            pass
    return ChatStats(session_start=datetime.now(EST).isoformat())

def save_stats(stats: ChatStats):
    try:
        with open(STATS_FILE, 'w') as f:
            json.dump(stats.model_dump(), f, indent=2)
    except Exception as e:
        logger.error(f"Save stats failed: {e}")

def update_stats(response_time: float, input_tokens: int = 0, output_tokens: int = 0):
    stats = load_stats()
    stats.total_queries += 1
    stats.total_response_time += response_time
    stats.avg_response_time = round(stats.total_response_time / stats.total_queries, 2)
    if input_tokens: stats.total_input_tokens += input_tokens
    if output_tokens: stats.total_output_tokens += output_tokens
    stats.total_tokens = stats.total_input_tokens + stats.total_output_tokens
    stats.last_query_time = datetime.now(EST).isoformat()
    save_stats(stats)
    return stats


# ─── PDF Processing (runs in API Gateway) ────────────────────

def chunk_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    """Process PDF into text chunks with metadata."""
    import fitz  # PyMuPDF
    
    doc = fitz.open(pdf_path)
    filename = Path(pdf_path).name
    
    # Extract text by page
    pages = []
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text = page.get_text()
        if text.strip():
            pages.append({"text": text, "page": page_num + 1})
    doc.close()
    
    # Chunk the text
    chunks = []
    for page_data in pages:
        text = page_data["text"]
        page_num = page_data["page"]
        
        # Split by chunks
        start = 0
        while start < len(text):
            end = min(start + CHUNK_SIZE, len(text))
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "metadata": {
                        "source": filename,
                        "page": page_num
                    }
                })
            start += CHUNK_SIZE - CHUNK_OVERLAP
    
    logger.info(f"Chunked '{filename}': {len(pages)} pages -> {len(chunks)} chunks")
    return chunks


# ─── FastAPI App ─────────────────────────────────────────────

app = FastAPI(
    title="PDF RAG API Gateway",
    description="API Gateway for PDF RAG microservices architecture",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {
        "message": "PDF RAG API Gateway",
        "version": "2.0.0",
        "architecture": "microservices",
        "services": {
            "vectordb": VECTORDB_SERVICE_URL,
            "llm": LLM_SERVICE_URL
        },
        "docs": "/docs"
    }


@app.get("/health")
async def health():
    """Health check - also checks downstream services."""
    vectordb_ok = False
    llm_ok = False
    
    try:
        result = await call_service("get", f"{VECTORDB_SERVICE_URL}/health")
        vectordb_ok = result.get("status") == "healthy"
    except:
        pass
    
    try:
        result = await call_service("get", f"{LLM_SERVICE_URL}/health")
        llm_ok = result.get("status") == "healthy"
    except:
        pass
    
    return {
        "status": "healthy" if (vectordb_ok and llm_ok) else "degraded",
        "services": {
            "api_gateway": "healthy",
            "vectordb": "healthy" if vectordb_ok else "unavailable",
            "llm": "healthy" if llm_ok else "unavailable"
        }
    }


@app.get("/status", response_model=StatusResponse)
async def get_status():
    """Get system status from all services."""
    try:
        # Check vector DB
        vector_db_exists = False
        total_chunks = 0
        vector_db_provider = None
        try:
            vdb_stats = await call_service("get", f"{VECTORDB_SERVICE_URL}/stats")
            total_chunks = vdb_stats.get("total_vectors", 0)
            vector_db_exists = total_chunks > 0
            vector_db_provider = vdb_stats.get("provider")
        except:
            pass
        
        # Count local PDFs
        pdfs_indexed = len(list(PDFS_DIR.glob("*.pdf"))) if PDFS_DIR.exists() else 0
        
        # Check LLM
        llm_connected = False
        llm_provider = None
        llm_model = None
        try:
            llm_health = await call_service("get", f"{LLM_SERVICE_URL}/health")
            llm_connected = llm_health.get("connected", False)
            llm_provider = llm_health.get("provider")
            llm_model = llm_health.get("model")
        except:
            pass
        
        return StatusResponse(
            status="ready" if vector_db_exists else "no_data",
            pdfs_indexed=pdfs_indexed,
            total_chunks=total_chunks,
            vector_db_exists=vector_db_exists,
            vector_db_provider=vector_db_provider,
            llm_connected=llm_connected,
            llm_provider=llm_provider,
            llm_model=llm_model
        )
    except Exception as e:
        logger.error(f"Status check failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload", response_model=PDFUploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """Upload, chunk PDF, and send chunks to Vector DB service."""
    try:
        if not file.filename.endswith('.pdf'):
            raise HTTPException(status_code=400, detail="Only PDF files are allowed")
        
        # Save PDF locally
        pdf_path = PDFS_DIR / file.filename
        content = await file.read()
        with open(pdf_path, 'wb') as f:
            f.write(content)
        logger.info(f"Saved PDF: {file.filename}")
        
        # Chunk the PDF
        chunks = chunk_pdf(str(pdf_path))
        pages_processed = len(set(c["metadata"]["page"] for c in chunks))
        
        # Send chunks to Vector DB service
        result = await call_service(
            "post",
            f"{VECTORDB_SERVICE_URL}/store",
            json={
                "chunks": chunks,
                "source_filename": file.filename
            }
        )
        
        logger.info(f"Stored {len(chunks)} chunks in Pinecone for '{file.filename}'")
        
        return PDFUploadResponse(
            message="PDF processed and indexed successfully",
            filename=file.filename,
            chunks_created=len(chunks),
            pages_processed=pages_processed
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    RAG query: Search vector DB -> Get context -> LLM inference.
    
    Orchestrates calls between Vector DB and LLM services.
    """
    start_time = time.time()
    
    try:
        # Step 1: Search Vector DB for relevant context
        search_result = await call_service(
            "post",
            f"{VECTORDB_SERVICE_URL}/search",
            json={"query": request.question, "top_k": 5}
        )
        
        results = search_result.get("results", [])
        if not results:
            return QueryResponse(
                answer="No relevant documents found. Please upload PDFs first.",
                sources=[],
                chat_history=request.chat_history,
                response_time=round(time.time() - start_time, 2)
            )
        
        # Step 2: Build context from search results
        context_parts = []
        sources = []
        for r in results:
            page = r.get("metadata", {}).get("page", "N/A")
            source = r.get("metadata", {}).get("source", "Unknown")
            text = r.get("text", "")
            context_parts.append(f"[Source: {source}, Page {page}]\n{text}")
            sources.append(Source(
                page=page,
                source=source,
                content=text[:200] + "..."
            ))
        
        context = "\n\n---\n\n".join(context_parts)
        
        # Step 3: Call LLM service
        llm_endpoint = "/chat" if request.use_conversation else "/qa"
        llm_result = await call_service(
            "post",
            f"{LLM_SERVICE_URL}{llm_endpoint}",
            json={
                "question": request.question,
                "context": context,
                "chat_history": request.chat_history
            }
        )
        
        response_time = time.time() - start_time
        input_tokens = llm_result.get("prompt_tokens", 0)
        output_tokens = llm_result.get("completion_tokens", 0)
        
        # Update stats
        update_stats(response_time, input_tokens, output_tokens)
        
        return QueryResponse(
            answer=llm_result.get("answer", "No answer generated"),
            sources=sources,
            chat_history=request.chat_history + [
                {"role": "user", "content": request.question},
                {"role": "assistant", "content": llm_result.get("answer", "")}
            ],
            response_time=round(response_time, 2),
            input_tokens=input_tokens,
            output_tokens=output_tokens
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/clear", response_model=ClearDBResponse)
async def clear_database(request: ClearDBRequest):
    """Clear vector database and optionally all data."""
    try:
        cleared_items = []
        
        # Clear Pinecone
        try:
            await call_service("post", f"{VECTORDB_SERVICE_URL}/clear")
            cleared_items.append("vector_database")
        except Exception as e:
            logger.warning(f"Failed to clear vector DB: {e}")
        
        if request.clear_all:
            # Clear local PDFs
            if PDFS_DIR.exists():
                for pdf in PDFS_DIR.glob("*.pdf"):
                    pdf.unlink()
                cleared_items.append("pdf_files")
            
            # Reset stats
            stats = ChatStats(session_start=datetime.now().isoformat())
            save_stats(stats)
            cleared_items.append("chat_stats")
        
        return ClearDBResponse(
            message="Database cleared successfully",
            cleared_items=cleared_items
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Clear failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/pdfs/{filename}")
async def delete_pdf(filename: str):
    """Delete a specific PDF and its vectors."""
    try:
        pdf_path = PDFS_DIR / filename
        if not pdf_path.exists():
            raise HTTPException(status_code=404, detail="PDF not found")
        
        # Delete from Pinecone
        try:
            await call_service(
                "post",
                f"{VECTORDB_SERVICE_URL}/delete",
                json={"source_filename": filename}
            )
        except Exception as e:
            logger.warning(f"Failed to delete vectors: {e}")
        
        # Delete local file
        pdf_path.unlink()
        
        remaining = len(list(PDFS_DIR.glob("*.pdf")))
        logger.info(f"Deleted PDF: {filename}, remaining: {remaining}")
        
        return {"message": f"PDF '{filename}' deleted", "remaining_pdfs": remaining}
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Delete PDF failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/pdfs")
async def list_pdfs():
    """List all uploaded PDFs."""
    try:
        pdfs = []
        if PDFS_DIR.exists():
            for pdf_file in PDFS_DIR.glob("*.pdf"):
                pdfs.append({
                    "filename": pdf_file.name,
                    "size": pdf_file.stat().st_size,
                    "modified": pdf_file.stat().st_mtime
                })
        return pdfs
    except Exception as e:
        logger.error(f"List PDFs failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats", response_model=ChatStats)
async def get_stats():
    stats = load_stats()
    # Compute duration server-side to avoid client/server clock mismatch
    if stats.session_start:
        try:
            start = datetime.fromisoformat(stats.session_start)
            now = datetime.now(EST)
            diff = now - start
            total_seconds = int(diff.total_seconds())
            days, remainder = divmod(max(0, total_seconds), 86400)
            hours, remainder = divmod(remainder, 3600)
            minutes, _ = divmod(remainder, 60)
            if days > 0:
                stats.session_duration = f"{days}d {hours}h {minutes}m"
            elif hours > 0:
                stats.session_duration = f"{hours}h {minutes}m"
            else:
                stats.session_duration = f"{minutes}m"
        except Exception:
            stats.session_duration = "N/A"
    return stats


@app.post("/stats/reset")
async def reset_stats():
    stats = ChatStats(session_start=datetime.now(EST).isoformat())
    save_stats(stats)
    return {"message": "Stats reset", "stats": stats}
