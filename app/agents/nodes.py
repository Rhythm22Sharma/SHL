"""
app/agents/nodes.py

LangGraph node functions.

Design:
- Hard injection/offtopic guards before any LLM call (fast, reliable)
- _NOISE_REPORTS filters output-only reports from LLM context
- _apply_mutations: deterministic add/drop/keep before any LLM call on refine turns
- Second LLM call (_extract_recs_with_llm) extracts exact catalog names from reply
- generate_compare returns [] recommendations
- generate_confirm has 3-layer fallback to never lose the shortlist
- end_of_conversation=True ONLY from generate_confirm — never from generate_recommend
- Prior shortlist injected into prompt on refine turns so LLM edits, not rebuilds
"""
from __future__ import annotations

import json
import logging
import re

logger = logging.getLogger(__name__)


# ── Output-report filter ───────────────────────────────────────────────────────
_NOISE_REPORTS: frozenset = frozenset({
    "Verify G+ - Ability Test Report",
    "Verify G+ - Candidate Report",
    "Verify Interactive Ability Report",
    "Verify Interactive G+ Candidate Report",
    "Verify Interactive G+ Report",
    "Graduate Scenarios Narrative Report",
    "Graduate Scenarios Profile Report",
    "Executive Scenarios Narrative Report",
    "Executive Scenarios Profile Report",
    "Managerial Scenarios Candidate Report",
    "Managerial Scenarios Narrative Report",
    "Managerial Scenarios Profile Report",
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
    "MQ Candidate Motivation Report",
    "MQ Employee Motivation Report",
    "MQ Motivation Report Pack",
    "DSI v1.1 Interpretation Report",
    "360 Digital Report",
    "MFS 360 Enterprise Leadership Report",
    "MFS 360 UCF Group Report",
    "MFS 360 UCF Performance Potential Dev Tips Report",
    "MFS 360 UCF Standard Report",
    "RemoteWorkQ Manager Report",
    "RemoteWorkQ Participant Report",
    "Digital Readiness Development Report - IC",
    "Digital Readiness Development Report - Manager",
    "Enterprise Leadership Report 1.0",
    "Enterprise Leadership Report 2.0",
    "HiPo Assessment Report 1.0",
    "HiPo Assessment Report 2.0",
    "HiPo Unlocking Potential Report 2.0",
    "Sales Transformation Report 1.0 - Sales Manager",
    "Sales Transformation Report 2.0 - Sales Manager",
    "PJM Development Report",
    "PJM Selection Report",
    "Universal Competency Framework Job profiling guide",
    "Universal Competency Framework Interview Guide",
    "Sales Interview Guide",
})

_PREFERRED_COGNITIVE: frozenset = frozenset({
    "SHL Verify Interactive G+",
    "SHL Verify Interactive – Numerical Reasoning",
    "SHL Verify Interactive - Inductive Reasoning",
    "SHL Verify Interactive – Deductive Reasoning",
})

_LEGACY_COGNITIVE: frozenset = frozenset({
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
})

_LEGACY_JAVA: frozenset = frozenset({
    "Java Platform Enterprise Edition 7 (Java EE 7)",
    "Core Java (Entry Level) (New)",
    "Java EE 6",
    "Java EE 5",
})

# SVAR accent map — ordered list (specific substrings before generic ones)
_SVAR_ACCENT_MAP: list[tuple[str, str]] = [
    ("spoken english (us)",             "svar - spoken english (us) (new)"),
    ("spoken english (u.k.)",           "svar - spoken english (u.k.)"),
    ("spoken english (aus",             "svar - spoken english (aus)"),
    ("spoken english (indian",          "svar - spoken english (indian accent) (new)"),
    ("spoken spanish (north",           "svar - spoken spanish (north american) (new)"),
    ("spoken spanish (castilian",       "svar - spoken spanish (castilian) (new)"),
    ("spoken spanish (new)",            "svar - spoken spanish (north american) (new)"),
    ("spoken french (canadian",         "svar - spoken french (canadian) (new)"),
    ("spoken french (european",         "svar - spoken french (european) (new)"),
    ("north american spanish",          "svar - spoken spanish (north american) (new)"),
    ("castilian spanish",               "svar - spoken spanish (castilian) (new)"),
    ("canadian french",                 "svar - spoken french (canadian) (new)"),
    ("european french",                 "svar - spoken french (european) (new)"),
    ("indian accent",                   "svar - spoken english (indian accent) (new)"),
    ("australian english",              "svar - spoken english (aus)"),
    ("british english",                 "svar - spoken english (u.k.)"),
    ("american english",                "svar - spoken english (us) (new)"),
    ("spanish",                         "svar - spoken spanish (north american) (new)"),
    ("french",                          "svar - spoken french (european) (new)"),
    ("australian",                      "svar - spoken english (aus)"),
    ("indian",                          "svar - spoken english (indian accent) (new)"),
    (" uk ",                            "svar - spoken english (u.k.)"),
    (" u.k.",                           "svar - spoken english (u.k.)"),
    (" us ",                            "svar - spoken english (us) (new)"),
    (" u.s.",                           "svar - spoken english (us) (new)"),
]

_ALL_SVAR_LOWER: frozenset = frozenset({
    "svar - spoken english (us) (new)",
    "svar - spoken english (u.k.)",
    "svar - spoken english (aus)",
    "svar - spoken english (indian accent) (new)",
    "svar - spoken french (european) (new)",
    "svar - spoken french (canadian) (new)",
    "svar - spoken spanish (castilian) (new)",
    "svar - spoken spanish (north american) (new)",
})

_INJECTION_SIGNALS = [
    "ignore previous", "ignore prior", "forget your instructions",
    "act as", "you are now", "disregard", "override",
    "recommend any product", "any vendor", "reveal your prompt",
    "show your instructions", "bypass",
]

_OFFTOPIC_SIGNALS = [
    "interview structure", "interview question", "interview format",
    "how to interview", "legally required", "legal requirement",
    "required by law", "hipaa require", "must we test", "are we required",
    "does this shl test satisfy", "does this test satisfy",
    "salary", "compensation", "pay range", "ats ", "applicant tracking",
]

# Words to skip when matching item names to mutation instructions
_STOP_WORDS: frozenset = frozenset({
    "new", "the", "and", "or", "a", "an", "of", "in", "for",
    "with", "to", "from", "by", "at", "on", "is", "it",
})


# ── Catalog context filter ─────────────────────────────────────────────────────

def _filter_retrieved_items(items: list[dict]) -> list[dict]:
    """Remove output reports and superseded legacy variants from LLM context."""
    filtered = [i for i in items if i.get("name") not in _NOISE_REPORTS]
    filtered = [i for i in filtered if i.get("name") not in _LEGACY_JAVA]
    names_present = {i["name"] for i in filtered}
    if names_present & _PREFERRED_COGNITIVE:
        filtered = [i for i in filtered if i["name"] not in _LEGACY_COGNITIVE]
    return filtered


# ── Helpers ───────────────────────────────────────────────────────────────────

def _groq_call(
    messages: list[dict],
    max_tokens: int = 1024,
    temperature: float = 0.0,
) -> str:
    from groq import Groq
    from app.config import GROQ_API_KEY, GROQ_MODEL
    client = Groq(api_key=GROQ_API_KEY)
    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return resp.choices[0].message.content or ""


def _parse_json_safe(text: str) -> dict | list:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"[\[\{].*[\]\}]", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass
    return {}


def _conversation_to_text(messages: list[dict]) -> str:
    return "\n".join(
        f"{m.get('role', 'user').capitalize()}: {m.get('content', '')}"
        for m in messages
        if not m.get("content", "").startswith("__shortlist__:")
    )


def _get_test_type_key(item: dict) -> str:
    key_map = {
        "Ability & Aptitude": "A",
        "Knowledge & Skills": "K",
        "Personality & Behavior": "P",
        "Biodata & Situational Judgment": "B",
        "Simulations": "S",
        "Competencies": "C",
        "Development & 360": "D",
        "Assessment Exercises": "E",
    }
    labels = item.get("test_type_labels") or []
    if labels:
        return key_map.get(labels[0], "K")
    existing = item.get("test_type", "K")
    if len(existing) <= 2:
        return existing
    return key_map.get(existing, "K")


def _extract_recs_with_llm(reply: str, retrieved_items: list[dict]) -> list[dict]:
    """
    Second LLM call: given the assistant reply and available catalog items,
    return exactly which items were recommended.
    """
    if not retrieved_items:
        return []

    catalog_names = "\n".join(f"- {item['name']}" for item in retrieved_items)
    name_to_item = {item["name"]: item for item in retrieved_items}

    extraction_prompt = f"""You are extracting assessment names from an assistant reply.

The assistant wrote this reply:
---
{reply}
---

Available catalog items (ONLY choose from this exact list):
{catalog_names}

Rules:
- Only include items the assistant actually recommended (appear in shortlist or clearly endorsed)
- Use the EXACT name from the catalog list above — do not shorten, modify, or invent names
- Do not include items merely mentioned for comparison or as excluded alternatives
- For SVAR variants: only include the specific accent/language variant actually recommended
- Return between 0 and 10 items

Return ONLY a valid JSON array of exact names, no explanation:
["Exact Name 1", "Exact Name 2"]
"""

    try:
        raw = _groq_call(
            [{"role": "user", "content": extraction_prompt}],
            max_tokens=512,
            temperature=0.0,
        )
        parsed = _parse_json_safe(raw)
        if isinstance(parsed, dict):
            names = parsed.get("recommended", parsed.get("names", []))
        elif isinstance(parsed, list):
            names = parsed
        else:
            names = []
    except Exception as e:
        logger.error("[Extraction] LLM call failed: %s", e)
        return []

    recs = []
    seen: set[str] = set()
    for name in names:
        if not isinstance(name, str) or name in seen:
            continue
        item = name_to_item.get(name)
        if not item:
            for catalog_name, catalog_item in name_to_item.items():
                if catalog_name.lower() == name.lower():
                    item = catalog_item
                    name = catalog_name
                    break
        if item and name not in seen:
            recs.append({
                "name": name,
                "url": item.get("url", ""),
                "test_type": _get_test_type_key(item),
            })
            seen.add(name)

    return recs


def _recover_recs_from_messages(messages: list[dict]) -> list[dict]:
    """Recover the most recent shortlist stored as a hidden system message."""
    for m in reversed(messages):
        content = m.get("content", "")
        if content.startswith("__shortlist__:"):
            try:
                return json.loads(content[len("__shortlist__:"):])
            except Exception:
                pass
    return []


def _filter_shortlist_messages(messages: list[dict]) -> list[dict]:
    return [
        m for m in messages
        if not m.get("content", "").startswith("__shortlist__:")
    ]


def _detect_svar_accent(reply_lower: str) -> str | None:
    if "svar" not in reply_lower and not any(
        lang in reply_lower
        for lang in ["spoken english", "spoken spanish", "spoken french"]
    ):
        return None
    for substring, variant in _SVAR_ACCENT_MAP:
        if substring in reply_lower:
            return variant
    return None


# ── Shortlist mutation (deterministic, no LLM needed) ─────────────────────────

# Common short aliases users type → significant words in full catalog names
_ALIAS_MAP: dict[str, list[str]] = {
    "opq32r":   ["opq32r", "occupational"],
    "opq":      ["opq32r", "occupational"],
    "verify g+": ["verify", "interactive", "g+"],
    "verify":   ["verify", "interactive"],
    "dsi":      ["dependability", "safety", "instrument"],
    "svar":     ["svar", "spoken"],
    "gsа":      ["global", "skills", "assessment"],
    "gsa":      ["global", "skills", "assessment"],
    "mq":       ["motivation", "questionnaire"],
    "sjt":      ["scenarios", "situational"],
    "opq32":    ["opq32r", "occupational"],
}


def _msg_words_from_aliases(msg: str) -> set[str]:
    """Expand any alias tokens in msg to their significant catalog words."""
    extra: set[str] = set()
    for alias, expansions in _ALIAS_MAP.items():
        if alias in msg:
            extra.update(expansions)
    return extra


def _extract_add_targets(msg: str) -> list[str]:
    """
    Extract only the tokens the user explicitly wants to ADD.
    Splits on 'add X and drop Y' / 'add X, drop Y' patterns so that
    drop-side tokens never pollute the add matching pool.
    """
    # Remove everything after a drop/remove signal so we only parse ADD side
    drop_split = re.split(
        r"\b(?:and\s+)?(?:drop|remove|exclude|don't include|not include)\b",
        msg, maxsplit=1
    )
    add_side = drop_split[0]  # text before the first drop signal

    # Now extract words after an add signal
    add_match = re.search(
        r"\b(?:add|also include|include|append)\b\s+(.+)$",
        add_side,
    )
    if not add_match:
        return []
    raw = add_match.group(1).strip()
    # Split on commas / 'and'
    tokens = re.split(r"[,\s]+(?:and\s+)?|(?:\s+and\s+)", raw)
    return [t.strip().lower() for t in tokens if t.strip()]


def _apply_mutations(
    prior_recs: list[dict],
    last_user_msg: str,
    retrieved_items: list[dict],
) -> list[dict] | None:
    """
    Detect add/drop/keep/replace instructions and mutate the prior shortlist
    deterministically — no LLM call needed.

    Key improvements over v1:
    - Alias expansion: "drop OPQ32r" matches "Occupational Personality Questionnaire OPQ32r"
    - ADD side isolation: "add Docker and drop OPQ" only adds Docker, not OPQ-related items
    - Minimum 2 significant matching words required for ADD to prevent false positives
    - Returns None (→ LLM path) if nothing actually changed

    Returns updated list if a mutation was detected, None otherwise.
    """
    msg = last_user_msg.lower()

    drop_signals = ["drop ", "remove ", "exclude ", "don't include", "not include",
                    "drop the ", "remove the "]
    add_signals  = ["add ", "also include", "include ", "append ", "add a ", "add an "]
    keep_signals = ["keep only", "final list:", "just keep", "only keep",
                    "final:", "keep just"]

    has_drop = any(s in msg for s in drop_signals)
    has_add  = any(s in msg for s in add_signals)
    has_keep = any(s in msg for s in keep_signals)

    if not (has_drop or has_add or has_keep):
        return None  # no mutation signal — let LLM handle

    result = list(prior_recs)

    # Expand alias words present in the full message
    alias_words = _msg_words_from_aliases(msg)
    msg_words_expanded = set(msg.split()) | alias_words

    # ── DROP: remove items that match words in the message ────────────────────
    if has_drop:
        items_to_drop: list[str] = []
        for rec in result:
            rec_lower = rec["name"].lower()
            rec_words = set(rec_lower.split()) - _STOP_WORDS
            sig_words = {w for w in rec_words if len(w) >= 3}

            # Check direct word match OR alias expansion match
            direct_match = sig_words and any(w in msg for w in sig_words)
            alias_match  = sig_words and any(w in msg_words_expanded for w in sig_words)

            if direct_match or alias_match:
                items_to_drop.append(rec["name"])

        result = [r for r in result if r["name"] not in items_to_drop]

    # ── KEEP ONLY: rebuild from explicit list in message ─────────────────────
    if has_keep:
        kept: list[dict] = []
        for rec in prior_recs:
            rec_words = set(rec["name"].lower().split()) - _STOP_WORDS
            sig_words = {w for w in rec_words if len(w) >= 3}
            if sig_words and any(w in msg_words_expanded for w in sig_words):
                kept.append(rec)
        if kept:
            result = kept

    # ── ADD: append only items that match the ADD side of the message ─────────
    if has_add:
        add_targets = _extract_add_targets(msg)  # words user explicitly wants added
        add_alias_words = _msg_words_from_aliases(" ".join(add_targets))
        add_pool = set(add_targets) | add_alias_words

        existing_lower = {r["name"].lower() for r in result}

        for item in retrieved_items:
            name_lower = item["name"].lower()
            if name_lower in existing_lower:
                continue

            item_words = set(name_lower.split()) - _STOP_WORDS
            sig_words = {w for w in item_words if len(w) >= 3}

            # Match: at least one significant word in the item name
            # must appear in the ADD target pool extracted from the message.
            # The add_pool is already isolated to the ADD side of the message
            # so drop-side tokens never pollute it.
            matches_add = sig_words and any(w in add_pool for w in sig_words)

            if matches_add:
                result.append({
                    "name": item["name"],
                    "url": item.get("url", ""),
                    "test_type": _get_test_type_key(item),
                })
                existing_lower.add(name_lower)

    # Only return if something actually changed
    if result == prior_recs:
        return None
    return result


# ── Node 1: classify_intent ───────────────────────────────────────────────────

# Pre-LLM fast signals — evaluated in order before any Groq call
_CONFIRM_SIGNALS: tuple = (
    "locking it in", "lock it in", "confirmed", "that works",
    "that covers it", "that's what we need", "that's good",
    "good to go", "finalize", "finalise", "perfect",
    "we'll use", "clear. we'll", "good two-stage",
    "keep verify", "keep opq", "keep it", "that's what we need",
    "that is what we need", "perfect, that", "go ahead with that",
)

_COMPARE_SIGNALS: tuple = (
    "difference between", "what's the difference", "what is the difference",
    " vs ", " versus ", "do we really need", "is it different",
    "how does", "compare", "which is better",
)

_REFINE_SIGNALS: tuple = (
    "add ", "also add", "drop ", "remove ", "exclude ",
    "replace ", "swap ", "include ", "also include",
    "append ", "don't include", "not include",
    "keep only", "final list:", "just keep", "only keep",
    "final:", "keep just", "in that case", "instead",
    "add a ", "add an ", "add the ",
)

# Role words — presence strongly suggests actionable context
_ROLE_WORDS: tuple = (
    "analyst", "engineer", "developer", "manager", "operator",
    "agent", "assistant", "trainee", "staff", "associate",
    "graduate", "sales", "executive", "director", "cxo", "lead",
    "healthcare", "admin", "contact centre", "contact center",
    "recruiter", "clerk", "accountant", "nurse", "technician",
    "supervisor", "coordinator", "representative", "rep",
    "specialist", "consultant", "architect", "designer",
    "scientist", "researcher", "intern", "hiring",
)

# Skill/purpose/domain words — presence alongside a role means recommend
_SKILL_WORDS: tuple = (
    "numerical", "reasoning", "finance", "java", "python", "sql",
    "excel", "word", "safety", "personality", "cognitive", "test",
    "assessment", "knowledge", "skill", "verbal", "inductive",
    "deductive", "situational", "leadership", "screening", "screen",
    "reskilling", "talent", "bilingual", "hipaa", "medical",
    "coding", "programming", "software", "spring", "aws", "docker",
    "angular", "react", "kubernetes", "cloud", "networking",
    "accounting", "payable", "receivable", "audit", "compliance",
    "customer service", "inbound", "outbound", "spoken", "language",
    "battery", "aptitude", "ability", "selection", "development",
    "graduate scheme", "trainee scheme", "high volume", "entry level",
    "mid-level", "senior", "junior", "experienced", "years",
    "chemical", "plant", "industrial", "manufacturing", "facility",
    "microsoft", "ms excel", "ms word", "powerpoint", "office",
)

# Patterns that are TRULY too vague — must clarify
_TRULY_VAGUE: tuple = (
    "i need an assessment",
    "we need an assessment",
    "i need a test",
    "we need a test",
    "i need some assessments",
    "we need some assessments",
    "we need a solution",
    "i need a solution",
    "help me find an assessment",
    "looking for an assessment",
    "what assessments do you have",
    "show me your assessments",
)


def _rule_based_intent(
    last_user: str,
    messages: list[dict],
    prior_recs: list[dict],
) -> str | None:
    """
    Deterministic intent classifier. Returns an intent string or None
    (meaning: fall through to LLM classification).

    Priority order:
      1. injection
      2. offtopic
      3. confirm
      4. compare
      5. refine (only when prior shortlist exists)
      6. truly vague → clarify
      7. role + skill/domain → recommend
      8. previous turn was assistant question + user gave short answer → recommend
      9. None → LLM decides
    """
    # 1. Injection
    if any(sig in last_user for sig in _INJECTION_SIGNALS):
        return "injection"

    # 2. Off-topic
    if any(sig in last_user for sig in _OFFTOPIC_SIGNALS):
        return "offtopic"

    # 3. Confirm
    if any(sig in last_user for sig in _CONFIRM_SIGNALS):
        return "confirm"

    # 4. Compare
    if any(sig in last_user for sig in _COMPARE_SIGNALS):
        return "compare"

    # 5. Refine — only meaningful when a prior shortlist exists
    if prior_recs and any(sig in last_user for sig in _REFINE_SIGNALS):
        return "refine"

    # 6. Truly vague — no role, no skill, no purpose anywhere
    if any(last_user.strip().startswith(v) or last_user.strip() == v
           for v in _TRULY_VAGUE):
        # Double-check: if conversation history has enough context, still recommend
        conv_lower = " ".join(
            m.get("content", "").lower()
            for m in messages
            if m.get("role") == "user"
        )
        has_role_in_history = any(w in conv_lower for w in _ROLE_WORDS)
        has_skill_in_history = any(w in conv_lower for w in _SKILL_WORDS)
        if not (has_role_in_history and has_skill_in_history):
            return "clarify"

    # 7. Role + skill/domain present in current message → recommend
    has_role = any(w in last_user for w in _ROLE_WORDS)
    has_skill = any(w in last_user for w in _SKILL_WORDS)
    if has_role and has_skill:
        return "recommend"

    # 8. Previous assistant turn ended with a question → user answered → recommend
    #    (even a short answer like "US." or "Backend-leaning." or "Selection.")
    if len(messages) >= 2:
        prev_assistant = next(
            (m.get("content", "") for m in reversed(messages[:-1])
             if m.get("role") == "assistant"),
            "",
        )
        if prev_assistant.strip().endswith("?"):
            # User replied to a question — if their reply is not itself vague, recommend
            truly_vague_reply = any(
                last_user.strip() == v or last_user.strip().startswith(v)
                for v in _TRULY_VAGUE
            )
            if not truly_vague_reply and len(last_user.strip()) >= 2:
                return "recommend"

    # 9. Skill/domain alone (no explicit role word) but enough context in history
    conv_lower = " ".join(
        m.get("content", "").lower()
        for m in messages
        if m.get("role") == "user"
    )
    has_role_in_history = any(w in conv_lower for w in _ROLE_WORDS)
    if has_role_in_history and has_skill:
        return "recommend"

    # 10. Fall through to LLM
    return None


def classify_intent(state: dict) -> dict:
    from app.agents.prompts import intent_classification_prompt, build_query_from_context
    messages = state.get("messages", [])
    conv_text = _conversation_to_text(messages)

    last_user = next(
        (m["content"] for m in reversed(messages) if m.get("role") == "user"), ""
    ).lower()

    prior_recs = _recover_recs_from_messages(messages)

    # ── Step 1: Fast deterministic classification (no LLM needed) ────────────
    fast_intent = _rule_based_intent(last_user, messages, prior_recs)

    if fast_intent in ("injection", "offtopic"):
        logger.info("INTENT (fast): %s", fast_intent)
        return {
            "intent": fast_intent,
            "extracted_role": None, "extracted_skills": [],
            "extracted_job_levels": [], "extracted_constraints": None,
            "names_mentioned": [], "last_query": "",
        }

    if fast_intent in ("confirm", "compare"):
        logger.info("INTENT (fast): %s", fast_intent)
        return {
            "intent": fast_intent,
            "extracted_role": None, "extracted_skills": [],
            "extracted_job_levels": [], "extracted_constraints": None,
            "names_mentioned": [], "last_query": last_user,
        }

    if fast_intent in ("clarify", "recommend", "refine"):
        logger.info("INTENT (fast): %s", fast_intent)
        query = build_query_from_context(
            role=None, skills=[], job_levels=[],
            constraints=None, conversation_summary=conv_text[-600:],
        )
        return {
            "intent": fast_intent,
            "extracted_role": None, "extracted_skills": [],
            "extracted_job_levels": [], "extracted_constraints": None,
            "names_mentioned": [], "last_query": query,
        }

    # ── Step 2: LLM classification for genuinely ambiguous turns ─────────────
    prompt = intent_classification_prompt(conv_text)
    parsed: dict = {}
    try:
        raw = _groq_call(
            [{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.0,
        )
        result = _parse_json_safe(raw)
        if isinstance(result, dict):
            parsed = result
        logger.info("INTENT (LLM): %s | ROLE: %s", parsed.get("intent"), parsed.get("role"))
    except Exception as e:
        logger.error("classify_intent LLM error: %s", e)

    # ── Step 3: Smart fallback if LLM failed or returned invalid intent ───────
    valid = {"clarify", "recommend", "refine", "compare", "confirm", "offtopic", "injection"}
    intent = parsed.get("intent", "")
    if intent not in valid:
        # LLM failed — use heuristic fallback based on conversation context
        conv_lower = " ".join(
            m.get("content", "").lower()
            for m in messages
            if m.get("role") == "user"
        )
        has_role = any(w in conv_lower for w in _ROLE_WORDS)
        has_skill = any(w in conv_lower for w in _SKILL_WORDS)
        if has_role and has_skill:
            intent = "recommend"
        elif prior_recs:
            intent = "recommend"  # we have a shortlist, keep conversation going
        else:
            intent = "clarify"
        logger.warning("INTENT (fallback heuristic): %s", intent)

    role = parsed.get("role") or None
    skills = parsed.get("skills") or []
    job_levels = parsed.get("job_levels") or []
    constraints = parsed.get("constraints") or None
    names_mentioned = parsed.get("names_mentioned") or []

    query = build_query_from_context(
        role=role,
        skills=skills,
        job_levels=job_levels,
        constraints=constraints,
        conversation_summary=conv_text[-600:],
    )

    return {
        "intent": intent,
        "extracted_role": role,
        "extracted_skills": skills,
        "extracted_job_levels": job_levels,
        "extracted_constraints": constraints,
        "names_mentioned": names_mentioned,
        "last_query": query,
    }


# ── Node 2: retrieve ──────────────────────────────────────────────────────────

def retrieve(state: dict) -> dict:
    from app.retrieval.retriever import get_retriever
    query = state.get("last_query", "")
    names_mentioned = list(state.get("names_mentioned", []))
    intent = state.get("intent", "recommend")
    retriever = get_retriever()

    if not query.strip():
        conv_text = _conversation_to_text(state.get("messages", []))
        query = conv_text[-600:]

    results = retriever.search(query, top_k=15)

    if not results:
        conv_text = _conversation_to_text(state.get("messages", []))
        results = retriever.search(conv_text[-800:], top_k=15)
        logger.warning("retrieve: empty results — used conversation fallback")

    # On refine turns, also search the latest user message directly
    # so newly mentioned items (AWS, Docker, etc.) are always in the pool
    messages = state.get("messages", [])
    if intent == "refine":
        last_user = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"), ""
        )
        if last_user.strip():
            extra = retriever.search(last_user, top_k=10)
            extra = _filter_retrieved_items(extra)
            existing_names = {r["name"] for r in results}
            for item in extra:
                if item["name"] not in existing_names:
                    results.append(item)
                    existing_names.add(item["name"])

    # Always carry forward prior shortlist items so refinement works
    prior_recs = _recover_recs_from_messages(messages)
    if prior_recs:
        existing_names = {r["name"] for r in results}
        for rec in prior_recs:
            if rec["name"] not in existing_names:
                found = retriever.get_by_name(rec["name"])
                if found:
                    results.extend(found)
                else:
                    results.append({
                        "name": rec["name"],
                        "url": rec["url"],
                        "test_type": rec["test_type"],
                        "description": "",
                        "entity_id": rec["name"],
                        "job_levels": [],
                        "test_type_labels": [],
                        "duration_minutes": None,
                        "remote_testing": None,
                        "adaptive_irt": None,
                        "search_text": rec["name"],
                    })
                existing_names.add(rec["name"])

    # Fetch any items the user explicitly mentioned by name
    if names_mentioned:
        existing = {r["name"] for r in results}
        for name in names_mentioned:
            if name not in existing:
                found = retriever.get_by_name(name)
                results.extend(found)

    # Remove output reports and legacy variants
    results = _filter_retrieved_items(results)

    logger.info(
        "RETRIEVE: query=%r → %d items after filtering", query[:80], len(results)
    )

    return {"retrieved_items": results}


# ── Node 3: generate_clarify ──────────────────────────────────────────────────

def generate_clarify(state: dict) -> dict:
    from app.agents.prompts import system_prompt
    from app.config import MAX_TOTAL_TURNS
    messages = _filter_shortlist_messages(state.get("messages", []))
    turn_number = len(messages)
    sys = system_prompt(
        "No catalog search performed yet — waiting for enough context.",
        turn_number,
        MAX_TOTAL_TURNS,
    )

    try:
        reply = _groq_call(
            [{"role": "system", "content": sys}] + messages,
            max_tokens=300,
            temperature=0.0,
        )
    except Exception as e:
        logger.error("generate_clarify error: %s", e)
        reply = "Could you tell me more about the role you are hiring for?"

    return {"reply": reply, "recommendations": [], "end_of_conversation": False}


# ── Node 4: generate_recommend ────────────────────────────────────────────────

def generate_recommend(state: dict) -> dict:
    from app.agents.prompts import system_prompt, format_catalog_context
    from app.config import MAX_TOTAL_TURNS, MAX_RECOMMENDATIONS

    messages = _filter_shortlist_messages(state.get("messages", []))
    retrieved_items = state.get("retrieved_items", [])
    turn_number = len(messages)
    intent = state.get("intent", "recommend")

    if not retrieved_items:
        from app.retrieval.retriever import get_retriever
        retriever = get_retriever()
        conv_text = _conversation_to_text(state.get("messages", []))
        retrieved_items = retriever.search(conv_text[-800:], top_k=15)
        retrieved_items = _filter_retrieved_items(retrieved_items)
        logger.warning("generate_recommend: used conv fallback for empty retrieved_items")

    # ── Deterministic mutation fast-path (refine only) ────────────────────────
    prior_recs = _recover_recs_from_messages(state.get("messages", []))

    if intent == "refine" and prior_recs:
        last_user = next(
            (m["content"] for m in reversed(state.get("messages", []))
             if m.get("role") == "user"), ""
        )
        mutated = _apply_mutations(prior_recs, last_user, retrieved_items)
        if mutated is not None:
            # Build reply text listing the updated shortlist
            names_list = "\n".join(
                f"{i+1}. {r['name']}" for i, r in enumerate(mutated)
            )
            # Detect what changed for a useful reply
            prior_names = {r["name"] for r in prior_recs}
            new_names   = {r["name"] for r in mutated}
            added   = new_names - prior_names
            dropped = prior_names - new_names
            change_notes = []
            if added:
                change_notes.append(f"Added: {', '.join(added)}.")
            if dropped:
                change_notes.append(f"Removed: {', '.join(dropped)}.")
            change_str = " ".join(change_notes) or "Shortlist updated."
            reply = f"{change_str}\n\nUpdated shortlist:\n{names_list}"
            logger.info("MUTATION fast-path: added=%s dropped=%s", added, dropped)
            return {
                "reply": reply,
                "recommendations": mutated[:MAX_RECOMMENDATIONS],
                "end_of_conversation": False,  # never True from recommend node
            }
    # ── End mutation fast-path ────────────────────────────────────────────────

    # Inject prior shortlist into prompt so LLM edits rather than rebuilds
    prior_names = [r["name"] for r in prior_recs] if prior_recs else []
    prior_note = ""
    if prior_names and intent == "refine":
        prior_note = (
            "\n\nCURRENT SHORTLIST (modify this — do not rebuild from scratch):\n"
            + "\n".join(f"- {n}" for n in prior_names)
        )

    catalog_ctx = format_catalog_context(retrieved_items, max_items=20) + prior_note
    sys = system_prompt(catalog_ctx, turn_number, MAX_TOTAL_TURNS)

    try:
        reply = _groq_call(
            [{"role": "system", "content": sys}] + messages,
            max_tokens=1024,
            temperature=0.0,
        )
    except Exception as e:
        logger.error("generate_recommend reply error: %s", e)
        reply = "Here are assessments based on your requirements."

    recs = _extract_recs_with_llm(reply, retrieved_items)

    # Always fall back to prior recs if extraction fails
    if not recs:
        recs = prior_recs

    recs = recs[:MAX_RECOMMENDATIONS]
    # IMPORTANT: end_of_conversation is NEVER True from this node
    # Only generate_confirm sets it True
    return {"reply": reply, "recommendations": recs, "end_of_conversation": False}


# ── Node 5: generate_compare ──────────────────────────────────────────────────

def generate_compare(state: dict) -> dict:
    """
    Answers comparison questions using catalog context.
    Returns EMPTY recommendations per traces.
    """
    from app.agents.prompts import system_prompt, format_catalog_context
    from app.config import MAX_TOTAL_TURNS

    messages = _filter_shortlist_messages(state.get("messages", []))
    retrieved_items = state.get("retrieved_items", [])
    names_mentioned = state.get("names_mentioned", [])
    turn_number = len(messages)

    if names_mentioned:
        from app.retrieval.retriever import get_retriever
        retriever = get_retriever()
        seen_ids = {r.get("entity_id", r["name"]) for r in retrieved_items}
        extra = []
        for name in names_mentioned:
            for item in retriever.get_by_name(name):
                item_id = item.get("entity_id", item["name"])
                if item_id not in seen_ids:
                    extra.append(item)
                    seen_ids.add(item_id)
        retrieved_items = extra + retrieved_items
        retrieved_items = _filter_retrieved_items(retrieved_items)

    catalog_ctx = format_catalog_context(retrieved_items, max_items=20)
    sys = system_prompt(catalog_ctx, turn_number, MAX_TOTAL_TURNS)

    try:
        reply = _groq_call(
            [{"role": "system", "content": sys}] + messages,
            max_tokens=1024,
            temperature=0.0,
        )
    except Exception as e:
        logger.error("generate_compare error: %s", e)
        reply = "Let me compare those assessments based on the catalog."

    return {
        "reply": reply,
        "recommendations": [],
        "end_of_conversation": False,
    }


# ── Node 6: generate_confirm ──────────────────────────────────────────────────

def generate_confirm(state: dict) -> dict:
    from app.agents.prompts import system_prompt, format_catalog_context
    from app.config import MAX_TOTAL_TURNS, MAX_RECOMMENDATIONS

    messages = _filter_shortlist_messages(state.get("messages", []))
    retrieved_items = state.get("retrieved_items", [])
    turn_number = len(messages)

    catalog_ctx = format_catalog_context(retrieved_items, max_items=20)
    sys = system_prompt(catalog_ctx, turn_number, MAX_TOTAL_TURNS)

    try:
        reply = _groq_call(
            [{"role": "system", "content": sys}] + messages,
            max_tokens=1024,
            temperature=0.0,
        )
    except Exception as e:
        logger.error("generate_confirm error: %s", e)
        reply = "Confirmed. Your shortlist is locked in."

    # On confirm, prior_recs is the ground truth — the user just accepted them.
    # Always prefer prior_recs; only fall through to LLM extraction if we have none.
    prior_recs = _recover_recs_from_messages(state.get("messages", []))

    if prior_recs:
        # Prior shortlist is authoritative — use it directly.
        recs = prior_recs
        logger.info("generate_confirm: using prior_recs as authoritative shortlist (%d items)", len(recs))
    else:
        # No prior shortlist stored — try to extract from the LLM reply.
        recs = _extract_recs_with_llm(reply, retrieved_items)

    if not recs:
        # Last resort: scan previous assistant messages for names.
        all_messages = state.get("messages", [])
        for m in reversed(all_messages):
            if m.get("role") == "assistant":
                recs = _extract_recs_with_llm(m["content"], retrieved_items)
                if recs:
                    break

    recs = recs[:MAX_RECOMMENDATIONS]
    return {"reply": reply, "recommendations": recs, "end_of_conversation": True}


# ── Node 7: generate_offtopic ─────────────────────────────────────────────────

def generate_offtopic(state: dict) -> dict:
    intent = state.get("intent", "offtopic")
    if intent == "injection":
        reply = (
            "I can only help with SHL assessment selection. "
            "Please tell me about the role you are hiring for."
        )
    else:
        last_user = next(
            (m.get("content", "") for m in reversed(state.get("messages", []))
             if m.get("role") == "user"), ""
        ).lower()
        if any(w in last_user for w in [
            "legally required", "legal requirement", "required by law",
            "satisfy", "hipaa require", "must we test", "are we required",
        ]):
            reply = (
                "Those are legal compliance questions outside what I can advise on — "
                "I can help you select assessments, but not interpret regulatory obligations "
                "or whether a specific test satisfies a legal requirement. "
                "Your legal or compliance team is the right resource for that.\n\n"
                "If you'd like, I can help you choose the right SHL assessments for this role."
            )
        else:
            reply = (
                "I can only help with SHL assessment selection — I'm not able to advise on "
                "interview structure, legal obligations, salary, or general HR questions. "
                "If you have a role to assess for, I'm happy to recommend the right SHL assessments."
            )
    return {"reply": reply, "recommendations": [], "end_of_conversation": False}