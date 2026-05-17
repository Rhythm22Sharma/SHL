"""
app/config.py — central place for every env-var and runtime constant.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
INDEX_DIR = ROOT_DIR / "index"

load_dotenv(ROOT_DIR / ".env")

GROQ_API_KEY: str = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL: str = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_TEMPERATURE: float = float(os.environ.get("GROQ_TEMPERATURE", "0.0"))
GROQ_MAX_TOKENS: int = int(os.environ.get("GROQ_MAX_TOKENS", "1024"))

HF_EMBED_MODEL: str = os.environ.get(
    "HF_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

CATALOG_PATH: Path = DATA_DIR / "shl_product_catalog.json"
CLEAN_CATALOG_PATH: Path = DATA_DIR / "catalog_clean.json"

FAISS_INDEX_PATH: Path = INDEX_DIR / "catalog.index"
FAISS_META_PATH: Path = INDEX_DIR / "catalog_meta.json"

# Raised to 25 to give RRF more candidates to fuse (k=20 is sharper, needs more input)
FAISS_TOP_K: int = int(os.environ.get("FAISS_TOP_K", "25"))
BM25_TOP_K: int = int(os.environ.get("BM25_TOP_K", "25"))

MAX_RECOMMENDATIONS: int = 10
MIN_RECOMMENDATIONS: int = 1

MAX_CLARIFY_TURNS: int = 3
MAX_TOTAL_TURNS: int = 8

API_HOST: str = os.environ.get("API_HOST", "0.0.0.0")
API_PORT: int = int(os.environ.get("PORT", "8000"))