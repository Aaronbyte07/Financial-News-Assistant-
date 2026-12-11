"""Structured output schema.

Two layers:
  * ``LLMExtraction`` is what the model (or the demo extractor) must return.
    Every item carries the ids of the source sentences it rests on, so it can
    be checked against the article.
  * ``ResearchBrief`` is the final, verified record shown to the user and
    exported. It separates what the source reports (``reported_facts``, each
    with a verbatim quote) from what the AI wrote (``summary`` and
    ``interpretation``), and records every guardrail decision.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

EntityType = Literal[
    "company", "commodity", "index", "currency", "central_bank",
    "government_or_regulator", "country_or_region", "person", "other",
]

EventCategory = Literal[
    "earnings", "guidance", "merger_acquisition", "monetary_policy", "macro_data",
    "supply_disruption", "regulation_legal", "management_change",
    "capital_markets", "geopolitical", "other",
]

SentenceIds = list[str]


class SummaryPoint(BaseModel):
    text: str = Field(description="One short sentence summarising part of the article.")
    sentence_ids: SentenceIds = Field(description="Ids like 'S3' of the source sentences this point restates.")


class Entity(BaseModel):
    name: str = Field(description="Name exactly as written in the article.")
    type: EntityType
    ticker: str | None = Field(default=None, description="Ticker only if the article states it.")
    sentence_ids: SentenceIds


class Event(BaseModel):
    category: EventCategory
    description: str = Field(description="What happened, in one sentence, using only the article.")
    sentence_ids: SentenceIds


class ReportedFact(BaseModel):
    statement: str = Field(description="A fact the article reports, in plain words.")
    quote: str = Field(description="A verbatim span copied from the cited sentence that supports the statement.")
    sentence_ids: SentenceIds


class Interpretation(BaseModel):
    text: str = Field(description="Why a development may matter. Analysis, not a fact, and never advice.")
    sentence_ids: SentenceIds = Field(description="Sentences the interpretation is based on.")


class LLMExtraction(BaseModel):
    """What the model must return. Kept flat and small so it is easy to
    validate and easy for a model to follow."""

    summary: list[SummaryPoint] = Field(description="Three to five points, most important first.")
    entities: list[Entity]
    events: list[Event]
    reported_facts: list[ReportedFact]
    interpretation: list[Interpretation] = Field(
        description="Up to three short notes on potentially important developments, clearly analysis."
    )


# ------------------------------------------------------------------ final record
class SourceInfo(BaseModel):
    title: str | None
    source_type: Literal["text", "url", "file"]
    reference: str = Field(description="URL, file name or 'pasted text'.")
    retrieved_at: str
    n_sentences: int
    n_characters: int
    truncated: bool


class GuardrailFinding(BaseModel):
    check: str
    severity: Literal["info", "warning", "removed"]
    detail: str
    item: str | None = None


class SentenceSentiment(BaseModel):
    sentence_id: str
    text: str
    label: str
    positive: float
    negative: float
    neutral: float
    confidence: float


class SentimentBlock(BaseModel):
    status: Literal["ok", "unavailable", "error"]
    model: str | None = None
    note: str
    headline: SentenceSentiment | None = None
    sentences: list[SentenceSentiment] = []
    counts: dict[str, int] = {}


class ResearchBrief(BaseModel):
    schema_version: str = "1.0"
    generated_at: str
    mode: Literal["llm", "demo"]
    provider: str
    model: str
    prompt_version: str
    source: SourceInfo
    headline: str | None
    summary: list[SummaryPoint]
    entities: list[Entity]
    events: list[Event]
    reported_facts: list[ReportedFact]
    interpretation: list[Interpretation]
    sentiment: SentimentBlock
    guardrails: list[GuardrailFinding]
    warnings: list[str]
    disclaimer: str
