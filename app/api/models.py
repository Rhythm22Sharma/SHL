"""
app/api/models.py
Pydantic v2 request/response models. Schema is NON-NEGOTIABLE per assignment.
"""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field, field_validator


class Message(BaseModel):
    role: str = Field(..., description="'user', 'assistant', or 'system'")
    content: str = Field(..., description="The message text")

    @field_validator("role")
    @classmethod
    def role_must_be_valid(cls, v: str) -> str:
        if v not in ("user", "assistant", "system"):
            raise ValueError(
                f"role must be 'user', 'assistant', or 'system', got '{v}'"
            )
        return v


class ChatRequest(BaseModel):
    messages: List[Message] = Field(
        ...,
        min_length=1,
        description="Full conversation history. Must contain at least one message.",
    )


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    reply: str

    # ALWAYS a JSON array — never null.
    # Use [] when clarifying, refusing, or no shortlist yet.
    recommendations: List[Recommendation] = Field(default_factory=list)

    end_of_conversation: bool = False


class HealthResponse(BaseModel):
    status: str = "ok"
