"""End-to-end analysis: document -> extraction -> guardrails -> FinBERT -> brief."""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import ValidationError

from . import guardrails
from .demo import demo_extract
from .ingest import SourceDocument
from .llm import LLMClient, LLMError, parse_json_object
from .prompts import PROMPT_VERSION, SYSTEM_PROMPT, output_schema, user_prompt
from .schema import LLMExtraction, ResearchBrief, SentimentBlock, SourceInfo
from .sentiment import FinBERTSentiment

DISCLAIMER = (
    "Research aid only. Summaries and interpretation are AI-generated and can be wrong; "
    "check every point against the cited source sentences. Nothing here is investment "
    "advice or a forecast of prices."
)
DEMO_DISCLAIMER = (
    "Research aid only. Demo mode: output comes from keyword rules and sentences copied "
    "from the article, not from an AI model. Nothing here is investment advice or a "
    "forecast of prices."
)
MAX_ATTEMPTS = 2


def run_llm(client: LLMClient, doc: SourceDocument) -> LLMExtraction:
    """Call the model; on invalid output, retry once with the validation error."""
    schema = output_schema()
    prompt = user_prompt(doc)
    last_error = ""
    for _ in range(MAX_ATTEMPTS):
        text = client.complete_json(SYSTEM_PROMPT, prompt + last_error, schema)
        try:
            return LLMExtraction.model_validate(parse_json_object(text))
        except (LLMError, ValidationError) as exc:
            msg = str(exc).splitlines()[0][:300]
            last_error = (f"\n\nYour previous answer was rejected: {msg}. "
                          "Return only a JSON object that matches the schema.")
    raise LLMError(f"The model did not return valid structured output after {MAX_ATTEMPTS} attempts.")


def analyse(
    doc: SourceDocument,
    client: LLMClient | None = None,
    sentiment: FinBERTSentiment | None = None,
) -> ResearchBrief:
    mode = "llm" if client is not None else "demo"
    extraction = run_llm(client, doc) if client is not None else demo_extract(doc)

    checked = guardrails.apply(extraction, doc)
    findings = guardrails.scan_injection(doc.text) + checked.findings
    ex = checked.extraction

    if sentiment is None:
        block = SentimentBlock(status="unavailable", note="FinBERT not enabled for this run.")
    else:
        cited = [sid for f in ex.reported_facts for sid in f.sentence_ids]
        block = sentiment.score(doc, cited or list(doc.sentence_map)[:5])

    warnings = []
    if mode == "demo":
        warnings.append("Demo mode: no LLM was called. Output comes from keyword rules and the "
                        "article's own sentences, and contains no AI interpretation.")
    if doc.truncated:
        warnings.append("The article was cut to the first 30,000 characters.")
    if len(doc.sentences) < 4:
        warnings.append("Very short article: there is little to summarise or verify.")
    if any(f.check == "prompt_injection" for f in findings):
        warnings.append("Instruction-like text was found in the article. It was treated as content; review the output.")
    removed = sum(f.severity == "removed" for f in findings)
    produced = (len(extraction.summary) + len(extraction.entities) + len(extraction.events)
                + len(extraction.reported_facts) + len(extraction.interpretation))
    if produced and removed / produced > 0.2:
        warnings.append(f"{removed} of {produced} extracted items failed verification and were removed. "
                        "Treat the remaining output with extra care.")
    if not ex.reported_facts:
        warnings.append("No verifiable facts with quotes were extracted.")

    return ResearchBrief(
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        mode=mode,
        provider=getattr(client, "provider", "demo") if client else "demo",
        model=getattr(client, "model", "rule-based") if client else "rule-based",
        prompt_version=PROMPT_VERSION if client else "n/a",
        source=SourceInfo(
            title=doc.title, source_type=doc.source_type, reference=doc.reference,
            retrieved_at=doc.retrieved_at, n_sentences=len(doc.sentences),
            n_characters=len(doc.text), truncated=doc.truncated,
        ),
        headline=doc.title,
        summary=ex.summary,
        entities=ex.entities,
        events=ex.events,
        reported_facts=ex.reported_facts,
        interpretation=ex.interpretation,
        sentiment=block,
        guardrails=findings,
        warnings=warnings,
        disclaimer=DISCLAIMER if mode == "llm" else DEMO_DISCLAIMER,
    )


def to_json(brief: ResearchBrief) -> str:
    return brief.model_dump_json(indent=2)


def to_markdown(brief: ResearchBrief, doc: SourceDocument | None = None) -> str:
    smap = doc.sentence_map if doc else {}

    def cite(ids):
        return " ".join(f"[{i}]" for i in ids)

    lines = [f"# Research note: {brief.headline or 'Untitled article'}", "",
             f"Source: {brief.source.reference} (retrieved {brief.source.retrieved_at})",
             f"Generated {brief.generated_at} in {brief.mode} mode ({brief.provider}, {brief.model}).", "",
             f"> {brief.disclaimer}", ""]
    if brief.warnings:
        lines += ["## Warnings", ""] + [f"- {w}" for w in brief.warnings] + [""]
    lines += ["## Summary (AI-generated)" if brief.mode == "llm" else "## Summary (extracted sentences)", ""]
    lines += [f"- {p.text} {cite(p.sentence_ids)}" for p in brief.summary] + [""]
    lines += ["## Reported in the source", ""]
    lines += [f"- {f.statement} {cite(f.sentence_ids)}\n  > \"{f.quote}\"" for f in brief.reported_facts] + [""]
    lines += ["## Entities", "", "| Name | Type | Ticker | Sentences |", "|---|---|---|---|"]
    lines += [f"| {e.name} | {e.type} | {e.ticker or ''} | {cite(e.sentence_ids)} |" for e in brief.entities] + [""]
    lines += ["## Events", ""] + [f"- **{e.category}**: {e.description} {cite(e.sentence_ids)}" for e in brief.events] + [""]
    if brief.interpretation:
        lines += ["## AI interpretation (analysis, not fact)", ""]
        lines += [f"- {i.text} (based on {cite(i.sentence_ids)})" for i in brief.interpretation] + [""]
    s = brief.sentiment
    lines += ["## FinBERT tone of source sentences", "", s.note, ""]
    if s.status == "ok":
        if s.headline:
            lines.append(f"- Headline: {s.headline.label} ({s.headline.confidence:.0%})")
        lines += [f"- [{x.sentence_id}] {x.label} ({x.confidence:.0%})" for x in s.sentences]
        lines.append("")
    if smap:
        lines += ["## Source sentences", ""] + [f"[{k}] {v}" for k, v in smap.items()] + [""]
    return "\n".join(lines)
