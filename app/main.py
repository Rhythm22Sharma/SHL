"""
main.py — application entry point

Startup sequence:
  1. Verify FAISS index exists (or build it on first run)
  2. Load the HybridRetriever singleton (loads embedding model + FAISS)
  3. Compile the LangGraph graph
  4. Start serving
"""

import asyncio
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("shl-recommender")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from app.api.routes import global_exception_handler, router
from app.config import API_HOST, API_PORT, CLEAN_CATALOG_PATH, FAISS_INDEX_PATH


def _ensure_indexes_built() -> None:
    """Build catalog + FAISS index on first run if they don't exist."""
    if not CLEAN_CATALOG_PATH.exists():
        logger.info("catalog_clean.json not found — running build_catalog.py …")
        from scripts.build_catalog import clean_catalog
        from app.config import CATALOG_PATH
        clean_catalog(CATALOG_PATH, CLEAN_CATALOG_PATH)

    if not FAISS_INDEX_PATH.exists():
        logger.info("FAISS index not found — running build_index.py …")
        from scripts.build_index import build_index
        from app.config import FAISS_META_PATH, HF_EMBED_MODEL
        build_index(CLEAN_CATALOG_PATH, FAISS_INDEX_PATH, FAISS_META_PATH, HF_EMBED_MODEL)


def _warm_retriever() -> None:
    from app.retrieval.retriever import get_retriever
    get_retriever()


def _warm_graph() -> None:
    from app.agents.graph import get_compiled_app
    get_compiled_app()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=== SHL Assessment Recommender starting up ===")
    loop = asyncio.get_event_loop()
    try:
        await loop.run_in_executor(None, _ensure_indexes_built)
        await loop.run_in_executor(None, _warm_retriever)
        await loop.run_in_executor(None, _warm_graph)
        logger.info("=== Startup complete — service ready ===")
    except Exception as exc:
        logger.exception("Startup failed: %s", exc)
    yield
    logger.info("=== Shutting down ===")


app = FastAPI(
    title="SHL Assessment Recommender",
    description="Conversational agent that recommends SHL Individual Test assessments.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(router)
app.add_exception_handler(Exception, global_exception_handler)


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=API_HOST,
        port=API_PORT,
        reload=False,
        log_level="info",
    )
