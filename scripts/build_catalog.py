"""
scripts/build_catalog.py

Reads raw SHL catalog JSON, cleans every field, and builds a rich
search_text for each item. This is the ONLY place domain vocabulary
lives — the retriever and LLM get NO hardcoded product mappings.

Rich search_text strategy:
  1. name (repeated 3x for BM25 weight)
  2. description (full text, 2x weight)
  3. test_type_labels + generic category synonyms
  4. job_levels + languages
  5. Per-item contextual keywords derived from the item's OWN name/description
     (no cross-product references)

Run once before build_index.py:
    python scripts/build_catalog.py
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import CATALOG_PATH, CLEAN_CATALOG_PATH  # noqa: E402

KEY_TO_CODE: dict[str, str] = {
    "Ability & Aptitude": "A",
    "Assessment Exercises": "E",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}

# Generic category-level synonyms — no product names, no cross-item references
_TYPE_SYNONYMS: dict[str, str] = {
    "Ability & Aptitude": (
        "cognitive aptitude reasoning numerical verbal inductive deductive "
        "analytical problem solving intelligence general ability abstract thinking"
    ),
    "Knowledge & Skills": (
        "technical skills knowledge programming coding software proficiency "
        "domain expertise job knowledge competency test"
    ),
    "Personality & Behavior": (
        "personality behavior behavioural style trait character work style "
        "leadership potential interpersonal communication teamwork motivation "
        "occupational questionnaire workplace values attitudes"
    ),
    "Biodata & Situational Judgment": (
        "situational judgement judgment SJT scenarios decision making "
        "work situations realistic job preview graduate scenarios"
    ),
    "Simulations": (
        "simulation exercise realistic work sample call center customer service "
        "in-basket job simulation live work test practical"
    ),
    "Competencies": (
        "competency framework profiling competencies structured assessment "
        "behavioral indicators skills audit reskilling development"
    ),
    "Development & 360": (
        "development 360 feedback multi-rater coaching growth learning "
        "potential career development talent review"
    ),
    "Assessment Exercises": (
        "assessment center exercise role play group exercise presentation "
        "in-tray in-basket written exercise"
    ),
}

# Per-item keyword supplements derived from patterns in the item name.
# These are generic hiring vocabulary expansions — no cross-product names.
def _item_keywords(name: str, description: str) -> str:
    """
    Return extra keywords for this specific item based on its name and description.
    This improves BM25 recall for abstract hiring vocabulary without hardcoding
    cross-product references.
    """
    kws: list[str] = []
    name_lower = name.lower()
    desc_lower = description.lower()

    # Safety / dependability items
    if any(w in name_lower for w in ["safety", "dependab", "dsi", "vigilance"]):
        kws += ["safety critical reliable dependable compliance procedure rule following integrity"]

    # Plant / industrial / manufacturing
    if any(w in name_lower or w in desc_lower for w in ["manufac", "industrial", "plant"]):
        kws += ["plant operator industrial manufacturing chemical facility frontline worker"]

    # Contact centre / customer service
    if any(w in name_lower for w in ["contact center", "contact centre", "customer serv", "phone simulation"]):
        kws += ["inbound calls agent customer support high volume screening call centre"]

    # Spoken language screens
    if "svar" in name_lower or "spoken" in name_lower:
        kws += ["spoken language screen english proficiency accent fluency pronunciation voice"]

    # Leadership / executive
    if any(w in name_lower or w in desc_lower for w in ["leadership", "executive", "cxo", "director", "managerial"]):
        kws += ["senior leadership executive management CXO director VP strategic thinking"]

    # Sales
    if any(w in name_lower or w in desc_lower for w in ["sales", "selling"]):
        kws += ["sales performance selling reskilling commercial revenue customer relationships pipeline"]

    # Graduate / entry level
    if any(w in name_lower or w in desc_lower for w in ["graduate", "entry level", "early career"]):
        kws += ["graduate scheme trainee fresh hire campus recruiting entry level early career"]

    # Cognitive / reasoning
    if any(w in name_lower for w in ["verify", "numerical", "inductive", "deductive", "reasoning", "g+"]):
        kws += ["cognitive test aptitude reasoning analytical thinking problem solving ability screening"]

    # HIPAA / healthcare / medical
    if any(w in name_lower or w in desc_lower for w in ["hipaa", "medical", "healthcare", "health"]):
        kws += ["healthcare medical admin patient records compliance HIPAA privacy"]

    # Technical / software roles
    if any(w in name_lower for w in ["java", "python", "sql", "aws", "docker", "spring", "angular",
                                      "restful", "linux", "networking", "coding"]):
        kws += ["software engineer developer technical programming backend frontend infrastructure"]

    # Skills audit / development
    if any(w in name_lower or w in desc_lower for w in ["global skills", "reskilling", "upskilling", "development report"]):
        kws += ["talent audit reskilling upskilling workforce development skills gap"]

    # Personality / OPQ
    if any(w in name_lower for w in ["opq", "personality questionnaire", "motivation questionnaire", "mq"]):
        kws += ["personality trait behavior style fit culture hiring selection development feedback"]

    return " ".join(kws)


def _fix_raw_json(raw: bytes) -> bytes:
    result = bytearray()
    in_string = False
    escape_next = False
    for byte in raw:
        if escape_next:
            escape_next = False
            result.append(byte)
        elif byte == ord("\\"):
            escape_next = True
            result.append(byte)
        elif byte == ord('"'):
            in_string = not in_string
            result.append(byte)
        elif in_string and byte == 0x0A:
            result.extend(b"\\n")
        elif in_string and byte == 0x0D:
            result.extend(b"\\r")
        else:
            result.append(byte)
    return bytes(result)


def _parse_duration(raw: str) -> int | None:
    if not raw:
        return None
    m = re.search(r"(\d+)", raw)
    return int(m.group(1)) if m else None


def _build_search_text(item: dict) -> str:
    """
    Build rich search_text for BM25 + embedding retrieval.
    All keywords are derived from THIS item's own data only.
    """
    name = item["name"]
    description = item.get("description", "")
    type_labels = item.get("test_type_labels", [])
    job_levels = item.get("job_levels", [])
    languages = item.get("languages", [])

    # Category synonyms (generic, no product names)
    synonyms = " ".join(
        _TYPE_SYNONYMS.get(label, "") for label in type_labels
    )

    # Item-specific contextual keywords
    item_kws = _item_keywords(name, description)

    parts = [
        name, name, name,          # triple weight for name in BM25
        description, description,  # double weight for description
        " ".join(type_labels),
        synonyms,
        item_kws,
        " ".join(job_levels),
        " ".join(languages[:5]),   # first 5 languages only
    ]
    return " ".join(p for p in parts if p).strip()


def clean_catalog(raw_path: Path, out_path: Path) -> list[dict]:
    print(f"Reading raw catalog from {raw_path} ...")
    raw_bytes = raw_path.read_bytes()
    fixed = _fix_raw_json(raw_bytes)
    raw_items: list[dict] = json.loads(fixed)
    print(f"  Raw items: {len(raw_items)}")

    cleaned: list[dict] = []
    for item in raw_items:
        name = (item.get("name") or "").strip().replace("\\n", " ").replace("\\r", "")
        if not name:
            continue

        link = (item.get("link") or "").strip()
        description = (item.get("description") or "").strip()

        test_type_labels: list[str] = [
            k for k in (item.get("keys") or []) if k in KEY_TO_CODE
        ]
        test_type_codes: list[str] = [KEY_TO_CODE[k] for k in test_type_labels]

        job_levels: list[str] = [
            lvl.strip()
            for lvl in (item.get("job_levels") or [])
            if lvl.strip()
        ]

        languages: list[str] = [
            lang.strip()
            for lang in (item.get("languages") or [])
            if lang.strip()
        ]

        duration_minutes = _parse_duration(item.get("duration_raw") or "")
        remote: bool = (item.get("remote") or "").lower() == "yes"
        adaptive: bool = (item.get("adaptive") or "").lower() == "yes"

        entry: dict = {
            "entity_id": str(item.get("entity_id", "")),
            "name": name,
            "url": link,
            "description": description,
            "test_type_labels": test_type_labels,
            "test_type_codes": test_type_codes,
            "test_type": test_type_codes[0] if test_type_codes else "K",
            "job_levels": job_levels,
            "languages": languages,
            "duration_minutes": duration_minutes,
            "remote_testing": remote,
            "adaptive_irt": adaptive,
        }
        entry["search_text"] = _build_search_text(entry)
        cleaned.append(entry)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(cleaned, fh, ensure_ascii=False, indent=2)

    print(f"  Cleaned items written: {len(cleaned)}")
    print(f"  Output: {out_path}")
    return cleaned


if __name__ == "__main__":
    clean_catalog(CATALOG_PATH, CLEAN_CATALOG_PATH)
