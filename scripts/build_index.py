"""
scripts/build_index.py
Reads data/catalog_clean.json, embeds every entry using HuggingFace
sentence-transformers, and writes:
    index/catalog.index       — FAISS IndexFlatIP (cosine after L2-norm)
    index/catalog_meta.json   — ordered list of catalog items (same row order as FAISS)

Run once (or whenever the catalog changes):
    python scripts/build_index.py
"""

import json
import sys
from pathlib import Path

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import (  # noqa: E402
    CLEAN_CATALOG_PATH,
    FAISS_INDEX_PATH,
    FAISS_META_PATH,
    HF_EMBED_MODEL,
)


def embed_texts(texts: list[str], model_name: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    print(f"  Loading embedding model '{model_name}' …")
    model = SentenceTransformer(model_name)
    print(f"  Encoding {len(texts)} texts …")
    vectors = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return vectors.astype(np.float32)


def build_index(
    clean_path: Path,
    index_path: Path,
    meta_path: Path,
    model_name: str,
) -> None:
    print(f"Reading cleaned catalog from {clean_path} …")
    with open(clean_path, encoding="utf-8") as fh:
        items: list[dict] = json.load(fh)
    print(f"  Items: {len(items)}")

    texts = [item["search_text"] for item in items]
    vectors = embed_texts(texts, model_name)
    dim = vectors.shape[1]
    print(f"  Embedding dim: {dim}")

    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    print(f"  FAISS index built — {index.ntotal} vectors")

    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    print(f"  Index written → {index_path}")

    meta = [
        {
            "idx": i,
            "entity_id": item["entity_id"],
            "name": item["name"],
            "url": item["url"],
            "description": item["description"],
            "test_type": item["test_type"],
            "test_type_labels": item["test_type_labels"],
            "test_type_codes": item["test_type_codes"],
            "job_levels": item["job_levels"],
            "languages": item["languages"],
            "duration_minutes": item["duration_minutes"],
            "remote_testing": item["remote_testing"],
            "adaptive_irt": item["adaptive_irt"],
            "search_text": item["search_text"],
        }
        for i, item in enumerate(items)
    ]
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print(f"  Metadata written → {meta_path}")


if __name__ == "__main__":
    build_index(CLEAN_CATALOG_PATH, FAISS_INDEX_PATH, FAISS_META_PATH, HF_EMBED_MODEL)
