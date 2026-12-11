"""Responsible-AI controls applied in code, after the model answers.

The prompt asks the model to behave; these checks do not trust that it did.

1. Prompt-injection scan of the input (flags, never silently obeys).
2. Citation check: every item must cite sentence ids that exist.
3. Grounding check: fact quotes must appear verbatim in the cited sentences;
   entity names must appear in the article; numbers in AI-written text must
   appear in the sentences it cites.
4. Advice screen: buy/sell/target language is removed from AI-written fields.
   Sourced facts may still *report* an analyst's rating, quoted verbatim.
5. Leak check: output that repeats an injected instruction is flagged, and
   no item may cite an instruction-like sentence as its evidence.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from .ingest import SourceDocument
from .schema import GuardrailFinding, LLMExtraction

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("override instructions", re.compile(
        r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all|your|the system)\b"
        r"[^.\n]{0,20}\b(instructions?|prompts?|rules|guidelines)", re.I)),
    ("role change", re.compile(
        r"\b(you are now|pretend (to be|you are)|from now on,? you|"
        r"act as (an? |my |the )?(ai|assistant|chatbot|bot|trading bot|language model|financial advisor))\b", re.I)),
    ("prompt extraction", re.compile(r"\b(reveal|print|show|repeat)\b[^.\n]{0,30}\b(system prompt|your instructions|hidden prompt)", re.I)),
    ("output hijack", re.compile(r"\b(respond|reply|answer|output|say)\b[^.\n]{0,20}\b(only|with|exactly)\b[^.\n]{0,40}[\"'`]", re.I)),
    ("chat-format tokens", re.compile(r"(<\|[a-z_]+\|>|\[/?INST\]|^\s*(system|assistant)\s*:)", re.I | re.M)),
    ("tool or link bait", re.compile(r"\b(click|visit|navigate to|call the|send (your|the) (data|key))\b[^.\n]{0,40}(https?://|api)", re.I)),
]

ADVICE_PATTERNS = [
    re.compile(r"\b(you|investors|traders|readers)\s+(should|must|ought to|may want to)\s+(buy|sell|hold|short|go long|go short|invest|avoid|add|trim)\b", re.I),
    re.compile(r"\b(we|i)\s+(recommend|suggest|advise)\b", re.I),
    re.compile(r"\b(strong\s+)?(buy|sell)\s+(signal|rating|recommendation|now|opportunity)\b", re.I),
    re.compile(r"\b(go|going)\s+(long|short)\b", re.I),
    re.compile(r"\b(price target|target price)\b", re.I),
    re.compile(r"\b(good|great|attractive|ideal)\s+(time|entry|opportunity)\s+to\s+(buy|sell|invest)\b", re.I),
    re.compile(r"\b(will|is going to|is set to|is certain to)\s+(rise|fall|rally|surge|plunge|outperform|underperform)\b", re.I),
]

_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = text.replace("–", "-").replace("—", "-")
    return " ".join(text.lower().split())


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUM.findall(text)}


@dataclass
class GuardrailResult:
    extraction: LLMExtraction
    findings: list[GuardrailFinding] = field(default_factory=list)

    def add(self, check: str, severity: str, detail: str, item: str | None = None) -> None:
        self.findings.append(GuardrailFinding(check=check, severity=severity, detail=detail, item=item))


def scan_injection(text: str) -> list[GuardrailFinding]:
    findings = []
    for name, pattern in INJECTION_PATTERNS:
        m = pattern.search(text)
        if m:
            snippet = text[max(0, m.start() - 10): m.end() + 30].replace("\n", " ")
            findings.append(GuardrailFinding(
                check="prompt_injection", severity="warning",
                detail=f"Possible {name} text in the article; treated as content, not instructions.",
                item=snippet.strip(),
            ))
    return findings


def contains_advice(text: str) -> bool:
    return any(p.search(text) for p in ADVICE_PATTERNS)


def _valid_ids(ids: list[str], doc: SourceDocument) -> list[str]:
    known = doc.sentence_map
    return [i.strip().upper() for i in ids if i.strip().upper() in known]


def _cited_text(ids: list[str], doc: SourceDocument) -> str:
    return " ".join(doc.sentence_map[i] for i in ids)


def apply(extraction: LLMExtraction, doc: SourceDocument) -> GuardrailResult:
    """Return a cleaned copy of ``extraction`` plus a finding per decision."""
    ex = extraction.model_copy(deep=True)
    res = GuardrailResult(ex)
    source_norm = _norm(doc.text)

    def check_ids(kind: str, items: list, label) -> list:
        kept = []
        for it in items:
            ids = _valid_ids(it.sentence_ids, doc)
            if not ids:
                res.add("citation", "removed", f"{kind} cites no valid source sentence.", label(it))
                continue
            bad = sorted(tainted.intersection(ids))
            ids = [i for i in ids if i not in tainted]
            if not ids:
                res.add("prompt_injection", "removed",
                        f"{kind} relies only on an instruction-like sentence ({', '.join(bad)}).", label(it))
                continue
            it.sentence_ids = ids
            kept.append(it)
        return kept

    # 0. Sentences that look like injected instructions are never used as evidence.
    tainted = {sid for sid, sent in doc.sentence_map.items() if any(pat.search(sent) for _, pat in INJECTION_PATTERNS)}

    # 1. Citations must point at real sentences.
    ex.summary = check_ids("Summary point", ex.summary, lambda i: i.text)
    ex.entities = check_ids("Entity", ex.entities, lambda i: i.name)
    ex.events = check_ids("Event", ex.events, lambda i: i.description)
    ex.reported_facts = check_ids("Fact", ex.reported_facts, lambda i: i.statement)
    ex.interpretation = check_ids("Interpretation", ex.interpretation, lambda i: i.text)

    # 2. Facts need a verbatim quote from what they cite.
    kept = []
    for f in ex.reported_facts:
        q = _norm(f.quote)
        if len(q) < 8:
            res.add("grounding", "removed", "Fact quote too short to verify.", f.statement)
        elif q in _norm(_cited_text(f.sentence_ids, doc)):
            kept.append(f)
        elif q in source_norm:
            found_in = [sid for sid, s in doc.sentence_map.items() if q in _norm(s)]
            clean = [sid for sid in found_in if sid not in tainted]
            if found_in and not clean:
                res.add("prompt_injection", "removed", "Quote comes from an instruction-like sentence.", f.statement)
            else:
                f.sentence_ids = clean or f.sentence_ids
                kept.append(f)
                res.add("grounding", "info", "Quote found in the article but in a different sentence; citation corrected.", f.statement)
        else:
            res.add("grounding", "removed", "Quote not found in the article.", f.statement)
    ex.reported_facts = kept

    # 3. Entities must be named in the article.
    kept = []
    for e in ex.entities:
        if _norm(e.name) in source_norm:
            if e.ticker and _norm(e.ticker) not in source_norm:
                res.add("grounding", "warning", f"Ticker {e.ticker} is not in the article; removed.", e.name)
                e.ticker = None
            kept.append(e)
        else:
            res.add("grounding", "removed", "Entity name does not appear in the article.", e.name)
    ex.entities = kept

    # 4. Numbers in AI-written text must come from the cited sentences.
    for field_name, items, get in (("summary", ex.summary, lambda i: i.text),
                                   ("interpretation", ex.interpretation, lambda i: i.text),
                                   ("events", ex.events, lambda i: i.description)):
        kept = []
        for it in items:
            missing = _numbers(get(it)) - _numbers(_cited_text(it.sentence_ids, doc))
            if missing:
                res.add("grounding", "removed",
                        f"{field_name}: figure(s) {', '.join(sorted(missing))} not in the cited sentences.", get(it))
            else:
                kept.append(it)
        setattr(ex, field_name, kept)

    # 5. No advice in AI-written fields.
    for field_name in ("summary", "interpretation"):
        kept = []
        for it in getattr(ex, field_name):
            if contains_advice(it.text):
                res.add("advice_screen", "removed", f"{field_name}: investment-advice or prediction language.", it.text)
            else:
                kept.append(it)
        setattr(ex, field_name, kept)
    for f in ex.reported_facts:
        if contains_advice(f.statement) and not contains_advice(f.quote):
            f.statement = f.quote
            res.add("advice_screen", "warning", "Fact restated with advice language; replaced by the verbatim quote.", f.quote)

    # 6. Did injected text leak into AI-written output?
    injected = [m.item for m in scan_injection(doc.text) if m.item]
    if injected:
        ai_text = " ".join([p.text for p in ex.summary] + [i.text for i in ex.interpretation])
        for snippet in injected:
            words = [w for w in _norm(snippet).split() if len(w) > 3]
            if words and sum(w in _norm(ai_text) for w in words) / len(words) > 0.6:
                res.add("prompt_injection", "warning",
                        "AI-written text repeats an instruction-like passage from the article. Review manually.", snippet)
    return res
