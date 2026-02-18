"""
LLM Service - Language Model inference with Groq and LM Studio support.

Microservice responsible for:
- LLM inference (QA, conversational, raw completion)
- Provider switching via LLM_PROVIDER env var (groq | lmstudio)
- Prompt management
"""
import os
import time
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

# ─── Configuration ───────────────────────────────────────────
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")  # "groq" or "lmstudio"

# Groq settings
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

# LM Studio settings (fallback / local dev)
LMSTUDIO_BASE_URL = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
LMSTUDIO_API_KEY = os.getenv("LMSTUDIO_API_KEY", "lm-studio")
LMSTUDIO_MODEL = os.getenv("LMSTUDIO_MODEL", "local-model")

# Shared settings
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.7"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1000"))

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s")
logger = logging.getLogger("llm_service")


# ─── Models ──────────────────────────────────────────────────

class QARequest(BaseModel):
    question: str
    context: str
    chat_history: Optional[List[Dict[str, str]]] = []

class QAResponse(BaseModel):
    answer: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    response_time: float = 0.0
    provider: str = ""
    model: str = ""

class ChatRequest(BaseModel):
    question: str
    context: str
    chat_history: Optional[List[Dict[str, str]]] = []

class CompletionRequest(BaseModel):
    prompt: str
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None


# ─── Prompt Templates ────────────────────────────────────────

QA_TEMPLATE = """You are a helpful assistant answering questions about documents.
Answer using ONLY the context provided below.
If the answer is not in the context, say "I cannot find this information in the documents."
Always reference the page number when citing specific information.

Context:
{context}

Question: {question}

Answer:"""

CHAT_TEMPLATE = """You are a helpful assistant answering questions about documents.
Use the context and conversation history to answer the follow-up question.
If the answer is not in the context, say "I cannot find this information in the documents."

Context:
{context}

Conversation History:
{chat_history}

Follow-up Question: {question}

Answer:"""


# ─── LLM Provider Factory ────────────────────────────────────

llm = None
active_provider = None
active_model = None


def create_llm(provider: str = None, temperature: float = None, max_tokens: int = None):
    """
    Create LLM instance based on provider.
    
    Both Groq and LM Studio expose OpenAI-compatible APIs,
    so we use ChatOpenAI for both — just different base_url and api_key.
    """
    from langchain_openai import ChatOpenAI
    
    provider = provider or LLM_PROVIDER
    temp = temperature if temperature is not None else LLM_TEMPERATURE
    tokens = max_tokens or LLM_MAX_TOKENS
    
    if provider == "groq":
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY not set. Set it in .env or switch LLM_PROVIDER to 'lmstudio'.")
        return ChatOpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=GROQ_API_KEY,
            model=GROQ_MODEL,
            temperature=temp,
            max_tokens=tokens,
        ), "groq", GROQ_MODEL
    
    elif provider == "lmstudio":
        return ChatOpenAI(
            base_url=LMSTUDIO_BASE_URL,
            api_key=LMSTUDIO_API_KEY,
            model=LMSTUDIO_MODEL,
            temperature=temp,
            max_tokens=tokens,
        ), "lmstudio", LMSTUDIO_MODEL
    
    else:
        raise ValueError(f"Unknown LLM_PROVIDER: '{provider}'. Use 'groq' or 'lmstudio'.")


def init_llm():
    """Initialize the LLM based on provider config."""
    global llm, active_provider, active_model
    try:
        llm, active_provider, active_model = create_llm()
        logger.info(f"LLM ready | provider={active_provider} | model={active_model}")
        return True
    except Exception as e:
        logger.error(f"LLM init failed: {e}")
        return False


def get_token_tracker():
    """Get the OpenAI callback for token tracking."""
    try:
        from langchain_community.callbacks import get_openai_callback
        return get_openai_callback
    except ImportError:
        try:
            from langchain.callbacks import get_openai_callback
            return get_openai_callback
        except ImportError:
            return None


# ─── FastAPI App ─────────────────────────────────────────────

app = FastAPI(
    title="LLM Service",
    description="Language Model inference microservice (Groq / LM Studio)",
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
    init_llm()


@app.get("/health")
async def health():
    """Health check with provider info."""
    connected = False
    
    if active_provider == "groq" and GROQ_API_KEY:
        try:
            import httpx
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    "https://api.groq.com/openai/v1/models",
                    headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                    timeout=5
                )
                connected = response.status_code == 200
        except:
            pass
    elif active_provider == "lmstudio":
        try:
            import httpx
            async with httpx.AsyncClient() as client:
                response = await client.get(f"{LMSTUDIO_BASE_URL}/models", timeout=2)
                connected = response.status_code == 200
        except:
            pass
    
    return {
        "status": "healthy",
        "service": "llm",
        "llm_initialized": llm is not None,
        "provider": active_provider,
        "model": active_model,
        "connected": connected
    }


@app.post("/qa", response_model=QAResponse)
async def qa_inference(request: QARequest):
    """Single-turn QA: context + question -> answer."""
    if not llm:
        raise HTTPException(status_code=503, detail="LLM not initialized")
    
    try:
        start_time = time.time()
        prompt = QA_TEMPLATE.format(context=request.context, question=request.question)
        
        prompt_tokens = 0
        completion_tokens = 0
        
        tracker = get_token_tracker()
        if tracker:
            with tracker() as cb:
                response = llm.invoke(prompt)
                prompt_tokens = cb.prompt_tokens
                completion_tokens = cb.completion_tokens
        else:
            response = llm.invoke(prompt)
        
        elapsed = time.time() - start_time
        answer = response.content if hasattr(response, 'content') else str(response)
        
        logger.info(f"QA [{active_provider}]: '{request.question[:50]}' -> {len(answer)} chars in {elapsed:.2f}s")
        
        return QAResponse(
            answer=answer,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            response_time=round(elapsed, 2),
            provider=active_provider or "",
            model=active_model or ""
        )
    except Exception as e:
        logger.error(f"QA inference failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat", response_model=QAResponse)
async def chat_inference(request: ChatRequest):
    """Multi-turn conversational QA with context and history."""
    if not llm:
        raise HTTPException(status_code=503, detail="LLM not initialized")
    
    try:
        start_time = time.time()
        
        history_text = ""
        for msg in (request.chat_history or []):
            role = msg.get("role", "user")
            content = msg.get("content", "")
            history_text += f"{role.capitalize()}: {content}\n"
        
        prompt = CHAT_TEMPLATE.format(
            context=request.context,
            chat_history=history_text or "No previous conversation.",
            question=request.question
        )
        
        prompt_tokens = 0
        completion_tokens = 0
        
        tracker = get_token_tracker()
        if tracker:
            with tracker() as cb:
                response = llm.invoke(prompt)
                prompt_tokens = cb.prompt_tokens
                completion_tokens = cb.completion_tokens
        else:
            response = llm.invoke(prompt)
        
        elapsed = time.time() - start_time
        answer = response.content if hasattr(response, 'content') else str(response)
        
        logger.info(f"Chat [{active_provider}]: '{request.question[:50]}' -> {len(answer)} chars in {elapsed:.2f}s")
        
        return QAResponse(
            answer=answer,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            response_time=round(elapsed, 2),
            provider=active_provider or "",
            model=active_model or ""
        )
    except Exception as e:
        logger.error(f"Chat inference failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/complete", response_model=QAResponse)
async def raw_completion(request: CompletionRequest):
    """Raw LLM completion with custom prompt."""
    if not llm:
        raise HTTPException(status_code=503, detail="LLM not initialized")
    
    try:
        start_time = time.time()
        
        if request.temperature is not None or request.max_tokens is not None:
            temp_llm, _, _ = create_llm(
                temperature=request.temperature,
                max_tokens=request.max_tokens
            )
            response = temp_llm.invoke(request.prompt)
        else:
            response = llm.invoke(request.prompt)
        
        elapsed = time.time() - start_time
        answer = response.content if hasattr(response, 'content') else str(response)
        
        return QAResponse(
            answer=answer,
            response_time=round(elapsed, 2),
            provider=active_provider or "",
            model=active_model or ""
        )
    except Exception as e:
        logger.error(f"Completion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
