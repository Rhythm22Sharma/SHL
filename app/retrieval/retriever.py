"""
app/retrieval/retriever.py

Hybrid retriever: FAISS (dense/semantic) + BM25 (sparse/lexical)
Fusion: Reciprocal Rank Fusion (RRF), k=20 (tuned for 377-item catalog)
"""

import json
import re
import string
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

_RETRIEVER: Optional["HybridRetriever"] = None


def get_retriever() -> "HybridRetriever":
    global _RETRIEVER
    if _RETRIEVER is None:
        from app.config import (
            FAISS_INDEX_PATH,
            FAISS_META_PATH,
            HF_EMBED_MODEL,
            FAISS_TOP_K,
            BM25_TOP_K,
        )
        _RETRIEVER = HybridRetriever(
            faiss_index_path=FAISS_INDEX_PATH,
            meta_path=FAISS_META_PATH,
            embed_model_name=HF_EMBED_MODEL,
            faiss_top_k=FAISS_TOP_K,
            bm25_top_k=BM25_TOP_K,
        )
    return _RETRIEVER


_PUNCT_RE = re.compile(r"[" + re.escape(string.punctuation) + r"]")


def _tokenise(text: str) -> list[str]:
    text = text.lower()
    text = _PUNCT_RE.sub(" ", text)
    return [t for t in text.split() if len(t) > 1]


# Items excluded from BM25 ranking — their short search_text causes BM25
# length normalisation to rank them above real assessments.
# Kept (valid in traces): OPQ Leadership Report, OPQ MQ Sales Report,
# Global Skills Development Report, Sales Transformation 2.0 IC
_BM25_EXCLUDED: frozenset = frozenset({
    # ── Verify output reports ─────────────────────────────────────────────────
    "Verify G+ - Ability Test Report",
    "Verify G+ - Candidate Report",
    "Verify Interactive Ability Report",
    "Verify Interactive G+ Candidate Report",
    "Verify Interactive G+ Report",
    # ── Scenario output reports ───────────────────────────────────────────────
    "Graduate Scenarios Narrative Report",
    "Graduate Scenarios Profile Report",
    "Executive Scenarios Narrative Report",
    "Executive Scenarios Profile Report",
    "Managerial Scenarios Candidate Report",
    "Managerial Scenarios Narrative Report",
    "Managerial Scenarios Profile Report",
    # ── OPQ output reports ────────────────────────────────────────────────────
    "OPQ Candidate Plus Report",
    "OPQ Candidate Report 2.0",
    "OPQ Emotional Intelligence Report",
    "OPQ Manager Plus Report",
    "OPQ Manager Plus Report 2.0",
    "OPQ Maximising your Learning Report",
    "OPQ Premium Plus Report",
    "OPQ Premium Plus Report 2.0",
    "OPQ Profile Report",
    "OPQ Team Impact Group Development Report",
    "OPQ Team Impact Individual Development Report",
    "OPQ Team Impact Selection Report",
    "OPQ Team Types and Leadership Styles Report",
    "OPQ Team Types & Leadership Styles Profile",
    "OPQ UCF Development Action Planner Report 1.0",
    "OPQ UCF Development Action Planner Report 2.0",
    "OPQ Universal Competency Report 1.0",
    "OPQ User Report",
    "OPQ User and Managers Report",
    # ── MQ output reports ─────────────────────────────────────────────────────
    "MQ Candidate Motivation Report",
    "MQ Employee Motivation Report",
    # ── DSI output reports ────────────────────────────────────────────────────
    "DSI v1.1 Interpretation Report",
    # ── 360 / MFS output reports ──────────────────────────────────────────────
    "360 Digital Report",
    "MFS 360 Enterprise Leadership Report",
    "MFS 360 UCF Group Report",
    "MFS 360 UCF Performance Potential Dev Tips Report",
    "MFS 360 UCF Standard Report",
    # ── Remote / Digital output reports ──────────────────────────────────────
    "RemoteWorkQ Manager Report",
    "RemoteWorkQ Participant Report",
    "Digital Readiness Development Report - IC",
    "Digital Readiness Development Report - Manager",
    # ── Enterprise / HiPo output reports ─────────────────────────────────────
    "Enterprise Leadership Report 1.0",
    "Enterprise Leadership Report 2.0",
    "HiPo Assessment Report 1.0",
    "HiPo Assessment Report 2.0",
    # ── Sales output reports (keep Sales Transformation IC assessment) ────────
    "Sales Transformation Report 1.0 - Sales Manager",
    "Sales Transformation Report 2.0 - Sales Manager",
    # ── Legacy Verify — modern Interactive variants should win ─────────────────
    "Verify - G+",
    "Verify - Numerical Ability",
    "Verify - Deductive Reasoning",
    "Verify - Inductive Reasoning (2014)",
    "Verify - General Ability Screen",
    "Verify - Following Instructions",
    "Verify - Technical Checking - Next Generation",
    "Verify - Verbal Ability - Next Generation",
    "Verify - Working with Information",
    "Verify Interactive Process Monitoring",
    "SHL Verify Interactive Numerical Calculation",
    # ── Legacy / irrelevant Java ──────────────────────────────────────────────
    "Java Platform Enterprise Edition 7 (Java EE 7)",
    "Core Java (Entry Level) (New)",
    "Java EE 6",
    "Java EE 5",
    "Java 8 (New)",
    # ── SQL Server variants (user needs SQL New, not SQL Server) ─────────────
    "SQL Server (New)",
    "SQL Server Integration Services (SSIS) (New)",
    # ── Irrelevant contact centre items ───────────────────────────────────────
    "Customer Service Phone Simulation",
    "Customer Service Phone Solution",
    "Sales & Service Phone Simulation",
    "Assessment and Development Center Exercises",
    # ── UCF guides (not assessments) ─────────────────────────────────────────
    "Universal Competency Framework Job profiling guide",
    "Universal Competency Framework Interview Guide",
})


class HybridRetriever:
    def __init__(
        self,
        faiss_index_path: Path,
        meta_path: Path,
        embed_model_name: str,
        faiss_top_k: int = 25,
        bm25_top_k: int = 25,
    ) -> None:
        print("[Retriever] Loading FAISS index ...")
        self._index = faiss.read_index(str(faiss_index_path))

        print("[Retriever] Loading catalog metadata ...")
        with open(meta_path, encoding="utf-8") as fh:
            self._meta: list[dict] = json.load(fh)

        print(f"[Retriever] Loading embedding model '{embed_model_name}' ...")
        from sentence_transformers import SentenceTransformer
        self._embed_model = SentenceTransformer(embed_model_name)

        print("[Retriever] Building BM25 corpus ...")
        corpus = [_tokenise(item["search_text"]) for item in self._meta]
        self._bm25 = BM25Okapi(corpus)

        # Build excluded index set once at init — O(1) lookup in _bm25_search
        self._bm25_excluded_indices: frozenset = frozenset(
            i for i, item in enumerate(self._meta)
            if item.get("name") in _BM25_EXCLUDED
        )

        self._faiss_top_k = faiss_top_k
        self._bm25_top_k = bm25_top_k
        print(
            f"[Retriever] Ready — {len(self._meta)} items indexed, "
            f"{len(self._bm25_excluded_indices)} excluded from BM25"
        )

    @staticmethod
    def _expand_query(query: str) -> str:
        """
        Map abstract hiring vocabulary to specific SHL catalog product terms.
        Uses product-name tokens only — no generic words that cause bleed.
        """
        expansions = {
            # ── Cognitive ─────────────────────────────────────────────────────
            "cognitive ability":
                "SHL Verify Interactive G+ numerical inductive deductive reasoning",
            "cognitive test":
                "SHL Verify Interactive G+ numerical inductive deductive reasoning",
            "cognitive":
                "SHL Verify Interactive G+ verify reasoning",
            "intelligence":
                "SHL Verify Interactive G+ verify reasoning",
            "aptitude":
                "SHL Verify Interactive G+ verify reasoning aptitude",
            "reasoning":
                "SHL Verify Interactive G+ verify inductive deductive numerical",
            "battery":
                "SHL Verify Interactive G+ OPQ32r graduate scenarios",
            # ── SJT ──────────────────────────────────────────────────────────
            "situational judgement":
                "Graduate Scenarios situational judgement SJT",
            "situational judgment":
                "Graduate Scenarios situational judgement SJT",
            "sjt":
                "Graduate Scenarios situational judgement",
            # ── Personality ───────────────────────────────────────────────────
            "personality":
                "Occupational Personality Questionnaire OPQ32r behavior",
            # ── Leadership / executive ────────────────────────────────────────
            "leadership":
                "OPQ Leadership Report OPQ Universal Competency Report 2.0 executive",
            "executive":
                "OPQ Leadership Report OPQ Universal Competency Report 2.0 CXO director",
            "cxo":
                "OPQ Leadership Report OPQ Universal Competency Report 2.0 executive",
            "director":
                "OPQ Leadership Report OPQ Universal Competency Report 2.0 director",
            "senior leadership":
                "OPQ Leadership Report OPQ Universal Competency Report 2.0 executive director",
            "benchmark":
                "OPQ Leadership Report OPQ Universal Competency Report 2.0 selection",
            # ── Contact centre ────────────────────────────────────────────────
            "contact centre":
                "SVAR Spoken English Contact Center Call Simulation New",
            "contact center":
                "SVAR Spoken English Contact Center Call Simulation New",
            "inbound calls":
                "SVAR Spoken English Contact Center Call Simulation New",
            "call centre":
                "SVAR Spoken English Contact Center Call Simulation New",
            "call center":
                "SVAR Spoken English Contact Center Call Simulation New",
            "spoken english":
                "SVAR Spoken English US UK Australian Indian accent New",
            "spoken language":
                "SVAR Spoken English language screen New",
            "english us":
                "SVAR Spoken English US New",
            "us english":
                "SVAR Spoken English US New",
            "english uk":
                "SVAR Spoken English UK New",
            "uk english":
                "SVAR Spoken English UK New",
            "australian english":
                "SVAR Spoken English Australian New",
            "indian english":
                "SVAR Spoken English Indian accent New",
            # ── Safety / industrial ───────────────────────────────────────────
            "safety":
                "Dependability Safety Instrument DSI manufacturing industrial",
            "dependability":
                "Dependability Safety Instrument DSI",
            "chemical facility":
                "Safety Dependability manufacturing industrial plant operator",
            "plant operator":
                "Safety Dependability manufacturing industrial",
            "industrial":
                "Manufacturing Industrial Safety Dependability 8.0",
            # ── Sales ─────────────────────────────────────────────────────────
            "sales":
                "OPQ MQ Sales Report Sales Transformation motivation",
            "reskilling":
                "Global Skills Assessment development report",
            "talent audit":
                "Global Skills Assessment development report OPQ",
            "re-skill":
                "Global Skills Assessment development report",
            # ── Graduate ──────────────────────────────────────────────────────
            "graduate":
                "Graduate Scenarios SHL Verify Interactive G+ OPQ32r",
            "management trainee":
                "Graduate Scenarios SHL Verify Interactive G+ OPQ32r",
            # ── Healthcare ────────────────────────────────────────────────────
            "hipaa":
                "HIPAA Security medical terminology healthcare",
            "medical":
                "Medical Terminology HIPAA healthcare",
            "healthcare":
                "HIPAA Security Medical Terminology DSI dependability",
        }
        q_lower = query.lower()
        extras = []
        for term, expansion in expansions.items():
            if term in q_lower:
                extras.append(expansion)
        if extras:
            return query + " " + " ".join(extras)
        return query

    def search(self, query: str, top_k: int = 15) -> list[dict]:
        expanded = self._expand_query(query)
        faiss_results = self._faiss_search(expanded)
        bm25_results = self._bm25_search(expanded)
        # k=20 is sharper than k=60 for a 377-item catalog
        ranked_indices = self._rrf_fuse(faiss_results, bm25_results, k=20)
        top_indices = ranked_indices[:top_k]
        return [self._meta[i] for i in top_indices]

    def get_by_name(self, name: str) -> list[dict]:
        """Exact → prefix → substring priority to avoid returning all variants."""
        name_lower = name.lower().strip()

        # Pass 1: exact match
        exact = [i for i in self._meta if i["name"].lower().strip() == name_lower]
        if exact:
            return exact

        # Pass 2: starts-with
        prefix = [i for i in self._meta if i["name"].lower().strip().startswith(name_lower)]
        if prefix:
            return prefix

        # Pass 3: substring fallback
        return [i for i in self._meta if name_lower in i["name"].lower()]

    def _faiss_search(self, query: str) -> list[tuple[int, float]]:
        vec = self._embed_model.encode(
            [query], normalize_embeddings=True
        ).astype(np.float32)
        distances, indices = self._index.search(vec, self._faiss_top_k)
        return [
            (int(idx), float(dist))
            for idx, dist in zip(indices[0], distances[0])
            if idx >= 0
        ]

    def _bm25_search(self, query: str) -> list[tuple[int, float]]:
        tokens = _tokenise(query)
        scores = self._bm25.get_scores(tokens)
        # Zero excluded items BEFORE ranking — they never consume top-k slots
        for idx in self._bm25_excluded_indices:
            scores[idx] = 0.0
        top_indices = np.argsort(scores)[::-1][: self._bm25_top_k]
        return [
            (int(i), float(scores[i]))
            for i in top_indices
            if scores[i] > 0
        ]

    @staticmethod
    def _rrf_fuse(
        faiss_results: list[tuple[int, float]],
        bm25_results: list[tuple[int, float]],
        k: int = 20,
    ) -> list[int]:
        scores: dict[int, float] = {}
        for rank, (idx, _) in enumerate(faiss_results):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
        for rank, (idx, _) in enumerate(bm25_results):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
        return sorted(scores, key=lambda i: scores[i], reverse=True)