"""
app/api/routes.py
FastAPI router: GET /health and POST /chat
"""

from __future__ import annotations

import json
import logging
from typing import List

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from app.api.models import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    Recommendation,
)

from app.config import (
    MAX_RECOMMENDATIONS,
    MAX_TOTAL_TURNS,
    MIN_RECOMMENDATIONS,
)

logger = logging.getLogger(__name__)
router = APIRouter()


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def extract_previous_recommendations(messages: list[dict]) -> list[dict]:
    """
    Stateless-safe shortlist recovery — two-layer strategy.

    Layer 1: hidden __shortlist__ system message (present when our own client
             echoes full history including system messages).
    Layer 2: parse catalog names from the most recent assistant reply text.
             This handles evaluator clients that strip system messages and only
             send user/assistant turns.
    """

    # ── Layer 1: hidden system message ────────────────────────────────────────
    for msg in reversed(messages):
        if msg.get("role") != "system":
            continue
        content = msg.get("content", "")
        if content.startswith("__shortlist__:"):
            try:
                data = json.loads(content[len("__shortlist__:"):])
                if isinstance(data, list) and data:
                    return data[:MAX_RECOMMENDATIONS]
            except Exception:
                continue

    # ── Layer 2: parse catalog names from ALL assistant replies ──────────────
    # We scan every assistant message (not just the last) because the shortlist
    # may be in an earlier recommend turn while the latest assistant turn is a
    # compare/clarify reply that doesn't repeat all names.
    all_assistant_content = " ".join(
        msg.get("content", "")
        for msg in messages
        if msg.get("role") == "assistant"
    )

    if not all_assistant_content.strip():
        return []

    try:
        from app.retrieval.retriever import get_retriever
        from app.agents.nodes import _get_test_type_key

        retriever = get_retriever()
        all_items: list[dict] = retriever._meta  # type: ignore[attr-defined]
        reply_lower = all_assistant_content.lower()

        # Normalise shorthand names the LLM writes in replies to their
        # exact catalog names, so the scan below can match them.
        _REPLY_ALIASES = {
            "verify g+":              "SHL Verify Interactive G+",
            "verify interactive g+":  "SHL Verify Interactive G+",
            "opq32r":                 "Occupational Personality Questionnaire OPQ32r",
            "opq 32r":                "Occupational Personality Questionnaire OPQ32r",
            " opq ":                  "Occupational Personality Questionnaire OPQ32r",
            "verify numerical":       "SHL Verify Interactive – Numerical Reasoning",
            "verify deductive":       "SHL Verify Interactive – Deductive Reasoning",
            "verify inductive":       "SHL Verify Interactive - Inductive Reasoning",
            "graduate scenarios":     "Graduate Scenarios",
            "executive scenarios":    "Executive Scenarios",
            "managerial scenarios":   "Managerial Scenarios",
        }
        expanded = all_assistant_content
        for alias, canonical in _REPLY_ALIASES.items():
            if alias in reply_lower:
                expanded += f" {canonical}"
        reply_lower = expanded.lower()

        found: list[dict] = []
        seen: set[str] = set()

        # Sort longest names first so "Core Java (Advanced Level) (New)"
        # is matched before a shorter "Core Java" substring.
        for item in sorted(all_items, key=lambda x: len(x["name"]), reverse=True):
            name = item["name"]
            if name in seen:
                continue
            if name.lower() in reply_lower:
                found.append({
                    "name": name,
                    "url": item.get("url", ""),
                    "test_type": _get_test_type_key(item),
                })
                seen.add(name)
                if len(found) >= MAX_RECOMMENDATIONS:
                    break

        return found

    except Exception:
        return []


# ──────────────────────────────────────────────────────────────────────────────
# Health
# ──────────────────────────────────────────────────────────────────────────────

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Readiness probe",
)
async def health() -> HealthResponse:

    return HealthResponse(
        status="ok"
    )


# ──────────────────────────────────────────────────────────────────────────────
# Chat
# ──────────────────────────────────────────────────────────────────────────────

@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Conversational assessment recommender",
)
async def chat(request: ChatRequest) -> ChatResponse:

    messages = [
        m.model_dump()
        for m in request.messages
    ]

    # ── Guard: turn cap ──────────────────────────────────────────────────────

    if len(messages) > MAX_TOTAL_TURNS:

        last_assistant = next(
            (
                m["content"]
                for m in reversed(messages)
                if m["role"] == "assistant"
            ),
            "We've reached the turn limit. Please start a new conversation.",
        )

        return ChatResponse(
            reply=last_assistant,
            recommendations=[],
            end_of_conversation=True,
        )

    # ── Guard: must contain user msg ─────────────────────────────────────────

    if not any(m["role"] == "user" for m in messages):

        raise HTTPException(
            status_code=422,
            detail=(
                "At least one message with role='user' is required."
            ),
        )

    # ────────────────────────────────────────────────────────────────────────
    # Recover prior shortlist and inject as hidden system message so the
    # agent nodes (_recover_recs_from_messages) can find it.
    # Layer 1 (system msg already present): pass through.
    # Layer 2 (parsed from assistant text): inject now.
    # ────────────────────────────────────────────────────────────────────────

    has_shortlist_msg = any(
        m.get("role") == "system"
        and m.get("content", "").startswith("__shortlist__:")
        for m in messages
    )

    if not has_shortlist_msg:
        prior_recs = extract_previous_recommendations(messages)
        if prior_recs:
            messages.append({
                "role": "system",
                "content": "__shortlist__:" + json.dumps(prior_recs),
            })
            logger.info(
                "Injected prior shortlist (%d items) from assistant text parse",
                len(prior_recs),
            )

    # ── Run graph ────────────────────────────────────────────────────────────

    try:

        from app.agents.graph import run_graph

        result = run_graph(messages)

    except Exception as exc:

        logger.exception(
            "Agent error: %s",
            exc,
        )

        return ChatResponse(
            reply=(
                "I'm having trouble processing your request right now. "
                "Could you please rephrase what role you're hiring for?"
            ),
            recommendations=[],
            end_of_conversation=False,
        )

    # ────────────────────────────────────────────────────────────────────────
    # Validate recommendations
    # ────────────────────────────────────────────────────────────────────────

    raw_recs = result.get(
        "recommendations"
    ) or []

    validated_recs: List[Recommendation] = []

    for rec in raw_recs[:MAX_RECOMMENDATIONS]:

        try:

            validated_recs.append(
                Recommendation(
                    name=str(rec.get("name", "")),
                    url=str(rec.get("url", "")),
                    test_type=str(
                        rec.get("test_type", "K")
                    ),
                )
            )

        except Exception:

            logger.warning(
                "Invalid recommendation skipped: %s",
                rec,
            )

            continue

    # ────────────────────────────────────────────────────────────────────────
    # Reply fallback
    # ────────────────────────────────────────────────────────────────────────

    reply: str = result.get(
        "reply",
        "",
    )

    if not reply:

        reply = (
            "Could you tell me more about the role "
            "you're hiring for?"
        )

    # ────────────────────────────────────────────────────────────────────────
    # end_of_conversation safety
    # ────────────────────────────────────────────────────────────────────────

    end: bool = result.get(
        "end_of_conversation",
        False,
    )

    is_refusal = (
        end
        and len(validated_recs) == 0
    )

    if (
        end
        and not is_refusal
        and len(validated_recs) < MIN_RECOMMENDATIONS
    ):

        end = False

    # ────────────────────────────────────────────────────────────────────────
    # Persist shortlist as hidden system message for Layer 1 recovery next turn.
    # Clients that echo system messages benefit from this.
    # Clients that strip system messages fall back to Layer 2 (text parse).
    # ────────────────────────────────────────────────────────────────────────

    if validated_recs:

        shortlist_payload = json.dumps([
            r.model_dump()
            for r in validated_recs
        ])

        logger.info(
            "Shortlist ready (%d items) — embedding in messages for next turn",
            len(validated_recs),
        )

        # Strip any stale shortlist system messages, then append fresh one
        messages = [
            m for m in messages
            if not (
                m.get("role") == "system"
                and m.get("content", "").startswith("__shortlist__:")
            )
        ]
        messages.append({
            "role": "system",
            "content": "__shortlist__:" + shortlist_payload,
        })

    # ────────────────────────────────────────────────────────────────────────
    # Final response
    # ────────────────────────────────────────────────────────────────────────

    return ChatResponse(
        reply=reply,
        recommendations=validated_recs,
        end_of_conversation=end,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Global exception handler
# ──────────────────────────────────────────────────────────────────────────────

async def global_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:

    logger.exception(
        "Unhandled exception: %s",
        exc,
    )

    return JSONResponse(
        status_code=500,
        content={
            "reply": (
                "An internal error occurred. "
                "Please try again."
            ),
            "recommendations": [],
            "end_of_conversation": False,
        },
    )